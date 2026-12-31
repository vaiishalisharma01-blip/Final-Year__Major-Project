"""Build the public, browser-based edition from the original CropSense source."""
import ast
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "final_build"
OUT = ROOT / "site"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(SRC))
from utils.model import ResNet9
from utils.fertilizer_disc import fertilizer_disc

# Extract the actual class order from the original app without loading it.
tree = ast.parse((SRC / "app.py").read_text(encoding="utf-8"))
classes = next(ast.literal_eval(n.value) for n in tree.body
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DISEASE_CLASSES" for t in n.targets))
# Refit the same algorithm from the repository's original dataset for reproducible
# browser inference, rather than depending on incompatible pickle versions.
features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
frame = pd.read_csv(SRC / "data/Crop_recommendation.csv")
forest = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=2)
forest.fit(frame[features], frame["label"])
trees = []
for est in forest.estimators_:
    t = est.tree_
    # Values are class probabilities at each node in current sklearn.
    values = t.value[:, 0, :]
    values = values / values.sum(axis=1, keepdims=True)
    trees.append([t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(),
                  t.threshold.tolist(), np.round(values, 8).tolist()])
(OUT / "forest.json").write_text(json.dumps({"classes": forest.classes_.tolist(), "trees": trees}, separators=(",", ":")))
samples = frame[features].iloc[:10]
(OUT / "fixtures.json").write_text(json.dumps([{"input": x, "expected": y} for x,y in zip(samples.values.tolist(), forest.predict(samples).tolist())]))
with (SRC / "data/fertilizer.csv").open(newline="") as f:
    fertilizer = {row["Crop"]: [float(row[k]) for k in ("N","P","K")] for row in csv.DictReader(f)}
(OUT / "fertilizer.json").write_text(json.dumps({"crops": fertilizer, "advice": fertilizer_disc}, ensure_ascii=False))
(OUT / "classes.json").write_text(json.dumps(classes))
model = ResNet9(3, len(classes))
state = torch.load(SRC / "models/plant_disease_model.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()
torch.set_num_threads(2)
sample = torch.zeros((1, 3, 256, 256))
with torch.no_grad():
    torch.onnx.export(model, sample, str(OUT / "disease.onnx"), input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
    expected = model(sample).numpy()
onnx.checker.check_model(str(OUT / "disease.onnx"))
session = ort.InferenceSession(str(OUT / "disease.onnx"), providers=["CPUExecutionProvider"])
actual = session.run(None, {"image": sample.numpy()})[0]
np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
assert actual.shape == (1, 38)
print("ONNX export matches original ResNet9 model")

shutil.copytree(SRC / "static", OUT / "static", dirs_exist_ok=True)
shutil.copy(ROOT / "pages/browser.js", OUT / "browser.js")
shutil.copy(ROOT / "pages/smoke.mjs", OUT / "smoke.mjs")
for template in (SRC / "template").glob("*.html"):
    s = template.read_text(encoding="utf-8")
    s = re.sub(r"\{\{\s*url_for\('static',\s*filename='([^']+)'\)\s*\}\}", r"./static/\1", s)
    s = re.sub(r'href="/([^"]*)"', lambda m: 'href="./' + m[1] + '"', s)
    s = s.replace("</head>", """<script>
const clean = new URL(location.href);
for (const key of [...clean.searchParams.keys()]) if (key.toLowerCase().startsWith('utm_')) clean.searchParams.delete(key);
if (clean.href !== location.href) history.replaceState(null, '', clean);
</script></head>""")
    if template.name in ("crop_recom.html", "fertilizer.html", "disease.html"):
        s = s.replace("<script>", '<script src="./browser.js"></script>\n<script>', 1)
        for endpoint, fn in (("predict", "crop"), ("recommend_fertilizer","fertilizer"), ("detect_disease", "disease")):
            s = s.replace(f"fetch('/{endpoint}',", f"CropSense.{fn}(")
        s = s.replace("Based on N/P/K, pH, rainfall & local weather data.", "Based on soil inputs and indicative city weather values (not live weather). Educational model only.")
        s = s.replace("Could not reach server. Is the app running?", "Could not load the model. Check your connection and try again.").replace("Could not reach server.", "Could not load the reference data. Please try again.")
        s = s.replace("Server error: ", "Unable to analyse image: ")
        s = s.replace("Disease detected. Isolate affected plants, remove infected leaves, and consult an agricultural expert for the appropriate fungicide or treatment plan.", "This is a model prediction, not a diagnosis. Consult a local agricultural expert before treating your plant.")
        s = s.replace("Your plant looks healthy! Continue regular watering, appropriate fertilization, and monitor for any changes.", "The model predicts a healthy class. Monitor the plant and consult an expert if symptoms persist.")
        if template.name=="crop_recom.html":
            s=s.replace("Fill in your soil data — results update instantly","Fill in soil data — uses indicative city weather, not live conditions.")
        if template.name=="disease.html":
            s=s.replace("Disease Detected", "Predicted Disease").replace("Treatment Needed", "Review recommended")
    if template.name=="chatbot2.html":
        s=re.sub(r'<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>', '', s)
        s=s.replace("bubble.innerHTML = isUser ? content : marked.parse(content);", "bubble.textContent = content; bubble.style.whiteSpace = 'pre-wrap';")
        s=s.replace("alert('Please enter your OpenRouter API key above to use the chatbot.');\n          return;", """appendMessage(message, true);
          input.value = '';
          appendMessage(localGuide(message));
          return;""")
        s=s.replace("function showTyping() {", """function localGuide(message) {
          const q = message.toLowerCase();
          if (/disease|leaf|blight|spot/.test(q)) return 'Leaf disease: use the Disease Detection tool with a clear leaf photo. Treat its result as a preliminary prediction and seek local expert advice.';
          if (/fertil|nitrogen|phosph|potassium|soil/.test(q)) return 'Soil health: get a soil test and enter the N, P and K values into the Fertilizer Advisor. Confirm any application with a local agricultural expert.';
          if (/water|rain|irrigat/.test(q)) return 'Water needs depend on crop, soil, weather and growth stage. Check soil moisture and local forecasts before irrigation.';
          if (/crop|plant|grow|seed/.test(q)) return 'Use Crop Recommendation with soil nutrients, pH, rainfall and your nearest city. The result is a model suggestion, not a guarantee of yield.';
          return 'I can guide you to crop recommendation, fertilizer advice, disease detection, or irrigation basics. Ask about one of those topics, or supply your own OpenRouter key for AI chat.';
        }
        function showTyping() {""")
        s=s.replace("Bot is specialized in agriculture topics: crops, soil, diseases, weather, and farming techniques.", "Built-in farming guide works without a key. Optional OpenRouter AI chat requires your own API key and an available model.")
        s=s.replace('<div class="chat-header">','<div class="chat-header"><a href="./">← Back to home</a>')
        s=s.replace('appendMessage(`<em style="color:red;">Error: ${error.message}. Please check your API key.</em>`);','appendMessage(`AI chat unavailable: ${error.message}. ` + localGuide(message));')
    if template.name=="index.html":
        s=s.replace("</body>", '<p style="text-align:center;padding:16px;font-size:14px;color:#385443">Educational demo · Crop model retrained on the original project data · Disease model converted from original ResNet9 weights · City weather is indicative.</p></body>')
    assert "{{ url_for" not in s
    (OUT / template.name).write_text(s, encoding="utf-8")
(OUT / ".nojekyll").touch()
print("Site generated:", OUT)

# Studio ya Video ya AI

Tovuti (Flask) kwenye Render + worker wa GPU kwenye Kaggle.
Mtumiaji anaandika tukio na mazungumzo, tovuti inaweka kazi kwenye foleni, worker wa Kaggle
anachukua kazi, anatengeneza video yenye sauti (Kandinsky 6.0 Lite), na kuirudisha tovuti.

## Faili
- `app.py` — seva ya Flask (foleni, API, kutoa video)
- `index.html` — ukurasa wa mtumiaji
- `worker.py` — unaendeshwa Kaggle (GPU)
- `render.yaml`, `requirements.txt` — mipangilio ya Render

## Hatua
1. GitHub: tengeneza repo, pakia faili zote.
2. Render: New → Blueprint → chagua repo. Baada ya deploy, nakili `WORKER_TOKEN` kutoka Environment.
3. Kaggle: weka Secrets `RENDER_URL` (mfano https://jina.onrender.com) na `WORKER_TOKEN`, kisha endesha worker.

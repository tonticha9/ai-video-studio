# Studio ya Video ya AI

Tovuti (Flask) kwenye Render + worker wa GPU kwenye Kaggle.
Mtumiaji anaelezea wahusika na scenes kadhaa; kila scene inakuwa clip, na clips zinaunganishwa kuwa video moja.

## Faili
- `app.py` - seva ya Flask (foleni, scenes nyingi, progress, API za worker)
- `index.html` - ukurasa wa mtumiaji
- `worker.py` - unaendeshwa Kaggle (GPU): tafsiri, video, sauti ya Kiswahili, ffmpeg
- `render.yaml`, `requirements.txt` - mipangilio ya Render

## Kaggle (Cell 0)
```
!pip install -q -U diffusers transformers accelerate bitsandbytes sentencepiece protobuf edge-tts av imageio-ffmpeg
```

## Mipangilio ya hiari ya worker (environment variables)
- `STRATEGY` = auto | gpu2_4bit | gpu2_none | offload
- `DTYPE` = fp16 | bf16
- `STEPS` = idadi ya hatua (chaguo-msingi 10)
- `EXPAND_PROMPTS=1` = model iandike upya prompt fupi kuwa ya kina
- `TRANSLATE=0` = zima tafsiri ya Kiswahili kwenda Kiingereza
- `TTS_ENGINE` = auto (sauti za Microsoft Edge kwanza, MMS akiba) | edge | mms

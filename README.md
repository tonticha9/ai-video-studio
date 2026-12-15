# Studio ya Video ya AI (v4)

Tovuti (Flask) kwenye Render + worker wa GPU kwenye Kaggle.

## Uwezo
- Mpango wa AI (LLM): anaelewa maandishi yasiyoeleweka, anagawa scenes, anauliza maswali, anapendekeza muda
- Miradi ya hadi sekunde 120 kwa sehemu (≈16 s kila moja): unaendelea sehemu moja baada ya nyingine, kisha unaunganisha
- Picha → Video, na picha ya rejea (hiari) kwa Maandishi → Video
- Asilimia (kaduara), makadirio ya muda, na logi ya moja kwa moja
- Sauti ya Kiswahili (Edge neural, MMS akiba), ubora Haraka/Wastani/Juu

## Render: environment variables
- `WORKER_TOKEN` (lazima)
- `GEMINI_API_KEY` (hiari lakini inapendekezwa: AI ielewe maandishi na kuuliza maswali; unaweza kutumia kitufe kilekile cha Food-detection, ila angalia kikomo cha maombi)
- `GEMINI_MODEL` (chaguo-msingi: gemini-flash-lite-latest, kama Food-detection)

## Kaggle (Cell 0)
```
!pip install -q -U diffusers transformers accelerate bitsandbytes sentencepiece protobuf edge-tts av imageio-ffmpeg
```

## Worker (hiari)
`STRATEGY` (auto|gpu2_4bit|gpu2_none|offload), `DTYPE`, `STEPS`, `EXPAND_PROMPTS=1`, `TRANSLATE=0`, `TTS_ENGINE` (auto|edge|mms)

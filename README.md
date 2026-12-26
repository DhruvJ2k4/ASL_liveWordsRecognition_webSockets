# Ten frames, one word

<a href="https://dhruvj2k4.github.io/#print-words"><img align="left" width="174" src=".github/readme/words.png" alt="Three positions on a strip of video frames"></a>

A still image captures a handshape. A short sequence captures motion. This Socket.IO service runs a MobileNetV2 and GRU model over a sliding window for **20 isolated ASL word classes**.

[Follow the sliding window](https://dhruvj2k4.github.io/#print-words) from one frame to the next. The feature extractor sees individual images. The recurrent layer gets the sequence.

<br clear="left">

![A ten-frame sequence goes through feature extraction and temporal classification](.github/readme/how.svg)

[Inspect recorded test clips](https://dhruvj2k4.github.io/lab/#hat) · [Model runtime](app/model_runtime.py) · [Vocabulary](app/labels.py)

## From webcam to prediction

The first half of the network, MobileNetV2, looks at what is in each frame. The second half, a GRU, looks at how that changes from one frame to the next. Each new frame pushes the oldest one out, so you get a fresh guess all the time, and a guess never holds up the frames behind it.

| Read first | What's in it |
|---|---|
| [`app/model_runtime.py`](app/model_runtime.py) | The ten-frame memory and the prediction, one thread per person |
| [`app/server.py`](app/server.py) | The live connection: frames in, words out |
| [`client_webcam.py`](client_webcam.py) | A small webcam client to copy from |

## Start a local stream

It needs Python 3.8 and a webcam. The model comes with the repo (45 MB).

```bash
git clone https://github.com/DhruvJ2k4/ASL_liveWordsRecognition_webSockets.git
cd ASL_liveWordsRecognition_webSockets
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.server:app --host 127.0.0.1 --port 8000
```

In a second terminal, run `python client_webcam.py`. Your webcam opens, and after ten frames the word and its score show up as you sign.

Open `/healthz` to verify model startup and `/labels` to inspect the vocabulary. Send a `frame` event holding a JPEG as base64 over Socket.IO, and it answers with a `prediction` event:

```json
{ "label": "hat", "score": 0.61 }
```

This example comes from a noise clip in the abstention test below. At 0.50 or below, the label is `none`. You can change the model path and the number of people allowed at once in [`app/config.py`](app/config.py).

## Testing abstention

A score above 0.50 selects a word. In a set of ten synthetic noise clips the model selected “hat” each time. That makes inputs with no signer an important separate test. A useful next measurement would be false activations per minute on idle video alongside per-class recall on signed clips.

The 20 labels describe the vocabulary. The repository contains inference code and weights, without a training pipeline or measured vocabulary-wide accuracy. It targets isolated words rather than continuous translation.

[Original notes](docs/notes) · [Static letter rules](https://github.com/DhruvJ2k4/ASL_alphabets)

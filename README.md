<p><img src=".github/readme/banner.svg" width="100%" alt="ASL live words, with moving hands drawn out of the project's own code"></p>

Sign a word at your webcam and this server says which one it saw, while you're still moving. It knows 20 words of American Sign Language.

[Run it](#run-it) &nbsp; [How it works](#how-it-works) &nbsp; [What it gets wrong](#what-it-cant-do-yet)

**November 2025: finished experiment.** I fixed the install and tidied the code in December 2026.

> book, chair, clothes, computer, drink, drum, family, football, go, hat, hello, kiss, like, play, school, street, table, university, violin, wall

## How it works

One picture isn't enough to read a signed word, because the meaning is in the movement. So the server keeps the last ten frames from your webcam and reads them together.

<p><img src=".github/readme/how.svg" width="100%" alt="Ten webcam frames go into a MobileNetV2 and GRU network, which returns one word of 20 if it scores more than 0.50"></p>

The first half of the network, MobileNetV2, looks at what is in each frame. The second half, a GRU, looks at how that changes from one frame to the next. Each new frame pushes the oldest one out, so you get a fresh guess all the time, and a guess never holds up the frames behind it.

| Read first | What's in it |
|---|---|
| [`app/model_runtime.py`](app/model_runtime.py) | The ten-frame memory and the prediction, one thread per person |
| [`app/server.py`](app/server.py) | The live connection: frames in, words out |
| [`client_webcam.py`](client_webcam.py) | A small webcam client to copy from |

## Run it

It needs Python 3.8 and a webcam. The model comes with the repo (45 MB).

```bash
git clone https://github.com/DhruvJ2k4/ASL_liveWordsRecognition_webSockets.git
cd ASL_liveWordsRecognition_webSockets
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

In a second terminal, run `python client_webcam.py`. Your webcam opens, and after ten frames the word and its score show up as you sign.

Any app can use the server. Send a `frame` event holding a JPEG as base64 over Socket.IO, and it answers with a `prediction` event:

```json
{ "label": "hat", "score": 0.61 }
```

At 0.50 or below, the label is `none`. You can change the model path and the number of people allowed at once in [`app/config.py`](app/config.py).

## What it can't do yet

- **It would rather guess than stay quiet.** I sent it pure random noise, and it answered "hat" with a score of 0.61. A higher threshold helps, but it really needs to be taught what "no sign" looks like.
- It has no accuracy figure. The training script isn't in this repo, so I can't show one I trust.
- 20 words is a demo. It can't follow a sentence.
- It's tied to TensorFlow 2.3, which is why the Python version is old.

Notes from the first version are in [`docs/notes`](docs/notes).

---

More by dhruv: [ASL alphabets](https://github.com/DhruvJ2k4/ASL_alphabets) reads single letters with plain rules, and [ElectricGuitar101](https://github.com/DhruvJ2k4/electricguitar101) listens to a guitar.

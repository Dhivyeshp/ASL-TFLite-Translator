# ASL TFLite Translator

**Turns fingerspelled ASL letters into text on a Raspberry Pi, with no internet.**

<p align="center">
  <a href="docs/demo.mp4"><img src="docs/demo.webp" alt="ASL Translator demo: hand landmarks are read and spelled into the word BADGE" width="100%"></a>
  <br><sub><a href="docs/demo.mp4">Watch with sound</a></sub>
</p>

<sub>The hands in the video are real samples from the training data in this repo.</sub>

## How it works

1. **MediaPipe** finds 21 points on your hand in each camera frame.
2. Their x, y and z positions become **63 numbers**.
3. A small **TensorFlow Lite** model (70 KB) turns those numbers into a letter.
4. Ten matching predictions in a row add the letter to your word, and word suggestions appear.

The included model knows **A, B, C, D, E, F, G and Y**. You can [record your own letters](#train-your-own-letters) to add more. J and Z need movement, so a single frame can't capture them.

## Run it

You need a webcam and Python. It was built on a Raspberry Pi 4B.

```bash
git clone https://github.com/Dhivyeshp/ASL-TFLite-Translator.git
cd ASL-TFLite-Translator
pip3 install opencv-python mediapipe numpy tflite-runtime
python3 asl_translator_custom.py
```

| Key | Action |
|---|---|
| `r` | Finish the word and start a new one |
| `q` | Quit |

`asl_translator_ishara.py` is a second version that uses a larger model covering A to Y (without J) and reads letters aloud. It also needs `pip3 install pyttsx3`.

## Train your own letters

```bash
pip3 install tensorflow scikit-learn pandas

python3 collect_landmarks.py    # records 200 samples of one letter; repeat for each
python3 prepare_dataset.py      # combines them into asl_dataset.csv
python3 train_asl_model.py      # trains the network and saves the labels
python3 convert_to_tflite.py    # writes custom_asl_model.tflite
```

The network is small on purpose: two hidden layers of 128 and 64 units.

## Ideas for next

- Smoother predictions across frames
- Letters that move, like J and Z
- Whole words and phrases

Thanks to [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) and TensorFlow Lite.

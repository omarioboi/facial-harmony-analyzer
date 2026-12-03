# Facial Harmony Analyzer

A single-page web app that measures a face from a photo and scores it against a fixed tier formula: 44 ratios (21 from a front photo, 23 from a side profile), each graded by how close it sits to an ideal range.

**Try it:** https://omarioboi.github.io/facial-harmony-analyzer/

Photos are processed in your browser. Nothing is uploaded.

## What it does

- Finds facial landmarks automatically (you can drag any point to correct it) and computes each ratio.
- Scores every ratio on a tier scale and combines them into one rating: `0.4·Harmony + 0.2·Dimorphism + 0.25·Body fat + 0.15·Features`.
- Shows a detail panel per ratio: your value, the ideal range, and where you land.
- Simulates the photo with one ratio, or all of them, moved toward the ideal, with a before/after slider.
- Corrects for head tilt and for close-up selfie lens distortion before measuring, and warns when a photo is unsuitable (smile, pout, turned head).
- Lets you choose a reference population, which shifts the ideal ranges.

## What the score is not

The rating is how well a photo matches one particular formula. It is not an objective measure of attractiveness, and it changes with the photo: lens, distance, angle and expression all move the numbers. Treat it as a toy.

## Run it locally

No build step. Serve the folder with any static server and open it:

```sh
python3 -m http.server 8000
# then open http://localhost:8000
```

Opening `index.html` straight from disk does not work, because the page fetches the model files.

## How it is put together

- `index.html` holds the whole app: markup, styles and script.
- `models/` holds three TensorFlow.js models: a face detector, the face-mesh landmark model, and MoveNet (used to crop the head in side profiles).
- Each model's weights are stored as `weights.json`: plain numbers, one tensor per line, in the order `model.json` lists them. The page rebuilds the binary buffer TensorFlow.js expects (`packWeights` in `index.html`). `tools/convert-weights.mjs` is the script that produced those files from the original binary shards and checked the round trip is byte-identical.
- TensorFlow.js and the detection libraries load from the jsDelivr CDN.

## Credits and licenses

The app's own code is under the [MIT License](LICENSE).

The models in `models/` are Google's MediaPipe face detection and Face Mesh models and the MoveNet SinglePose Lightning model, as distributed for TensorFlow.js. They, and the TensorFlow.js libraries the page loads ([tfjs](https://github.com/tensorflow/tfjs), [tfjs-models](https://github.com/tensorflow/tfjs-models)), are published under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The only change made to the models is the weight storage format described above.

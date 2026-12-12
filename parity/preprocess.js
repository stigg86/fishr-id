// Reference browser implementation of the fishr-id preprocessing contract
// (fishrid/images.py PREPROCESS_CONTRACT, also exported as preprocess.json).
// Copy this into FISHR rather than re-deriving it: a mismatch here is the
// most likely way to lose accuracy silently in the app.
//
//   const model = await tf.loadGraphModel("/models/fishr-id/model.json");
//   const x = await fishridInput(fileOrBlob);          // [1,224,224,3] float32
//   const probs = await model.predict(x).data();        // calibrated already
//   x.dispose();
//
// createImageBitmap applies EXIF orientation with imageOrientation
// "from-image", so phone photos come out upright.

const SIZE = 224;
const PAD = 114;

export async function fishridInput(blob, tf = globalThis.tf) {
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" });
  const s = Math.max(bmp.width, bmp.height);
  // 1) pad to a square grey canvas, image centred (full resolution)
  const sq = new OffscreenCanvas(s, s);
  const g = sq.getContext("2d");
  g.fillStyle = `rgb(${PAD},${PAD},${PAD})`;
  g.fillRect(0, 0, s, s);
  g.drawImage(bmp, Math.floor((s - bmp.width) / 2), Math.floor((s - bmp.height) / 2));
  bmp.close();
  // 2) resize to 224x224 with high-quality smoothing (antialiased downscale)
  const out = new OffscreenCanvas(SIZE, SIZE);
  const o = out.getContext("2d");
  o.imageSmoothingEnabled = true;
  o.imageSmoothingQuality = "high";
  o.drawImage(sq, 0, 0, SIZE, SIZE);
  const img = o.getImageData(0, 0, SIZE, SIZE);
  // 3) RGB float32 0..255, NHWC; no normalisation (the model rescales itself)
  return tf.tidy(() => tf.browser.fromPixels(img, 3).toFloat().expandDims(0));
}

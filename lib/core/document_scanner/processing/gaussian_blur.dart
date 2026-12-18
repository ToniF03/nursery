import 'dart:typed_data';

Uint8List applyGaussianBlur(Uint8List pixels, int width, int height) {
  if (width <= 0 || height <= 0 || pixels.length != width * height) {
    throw ArgumentError('Invalid pixel buffer dimensions.');
  }

  const kernel = [1, 4, 6, 4, 1];
  const divisor = 16;
  final temp = Uint16List(pixels.length);
  final output = Uint8List(pixels.length);

  int reflect(int index, int length) {
    if (length <= 1) return 0;
    var reflectedIndex = index;
    while (reflectedIndex < 0 || reflectedIndex >= length) {
      reflectedIndex = reflectedIndex < 0
          ? -reflectedIndex
          : 2 * length - 2 - reflectedIndex;
    }
    return reflectedIndex;
  }

  for (var y = 0; y < height; y++) {
    final rowOffset = y * width;
    for (var x = 0; x < width; x++) {
      var sum = 0;
      for (var offset = -2; offset <= 2; offset++) {
        sum +=
            pixels[rowOffset + reflect(x + offset, width)] * kernel[offset + 2];
      }
      temp[rowOffset + x] = sum;
    }
  }

  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      var sum = 0;
      for (var offset = -2; offset <= 2; offset++) {
        sum +=
            temp[reflect(y + offset, height) * width + x] * kernel[offset + 2];
      }
      output[y * width + x] = (sum + divisor * divisor ~/ 2) ~/ 256;
    }
  }

  return output;
}

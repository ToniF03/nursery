import 'dart:typed_data';

void validatePixelBuffer(
  Uint8List pixels,
  int width,
  int height,
) {
  if (width <= 0 || height <= 0) {
    throw ArgumentError('Image dimensions must be positive.');
  }

  if (pixels.length != width * height) {
    throw ArgumentError(
      'Image dimensions do not match the pixel data.',
    );
  }
}

import 'dart:typed_data';

import 'package:image/image.dart' as img;

Uint8List mirrorImage(Uint8List encodedImageBytes) {
  final decoded = img.decodeImage(encodedImageBytes);
  if (decoded == null) {
    throw const FormatException('Image could not be decoded.');
  }

  final oriented = img.bakeOrientation(decoded);
  final mirrored = img.flipHorizontal(oriented);
  return Uint8List.fromList(img.encodeJpg(mirrored, quality: 92));
}

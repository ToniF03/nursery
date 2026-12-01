import 'dart:typed_data';

import 'package:image/image.dart' as img;

typedef ImageTransformRequest = ({
  Uint8List imageBytes,
  bool flipHorizontal,
  int quarterTurns,
});

Uint8List transformImage(ImageTransformRequest request) {
  final decoded = img.decodeImage(request.imageBytes);
  if (decoded == null) {
    throw const FormatException('Image could not be decoded.');
  }

  var transformed = img.bakeOrientation(decoded);
  final quarterTurns = request.quarterTurns % 4;
  if (quarterTurns != 0) {
    transformed = img.copyRotate(transformed, angle: quarterTurns * 90);
  }
  if (request.flipHorizontal) {
    transformed = img.flipHorizontal(transformed);
  }

  return Uint8List.fromList(img.encodeJpg(transformed));
}

Uint8List mirrorImage(Uint8List encodedImageBytes) {
  return transformImage((
    imageBytes: encodedImageBytes,
    flipHorizontal: true,
    quarterTurns: 0,
  ));
}

Uint8List rotateImageClockwise(Uint8List imageBytes) {
  return transformImage((
    imageBytes: imageBytes,
    flipHorizontal: false,
    quarterTurns: 1,
  ));
}

Uint8List rotateImageCounterClockwise(Uint8List imageBytes) {
  return transformImage((
    imageBytes: imageBytes,
    flipHorizontal: false,
    quarterTurns: -1,
  ));
}

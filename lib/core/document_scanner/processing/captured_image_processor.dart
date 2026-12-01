import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/document_scanner_pipeline.dart';
import 'package:nursery/core/document_scanner/processing/perspective_transform.dart';
import 'package:nursery/models/document_corners.dart';

/// Finds and rectifies the document in captured bytes, entirely in memory.
Uint8List processCapturedDocument(Map<String, Object?> request) {
  final encodedImage = request['imageBytes']! as Uint8List;
  final decoded = img.decodeImage(encodedImage);
  if (decoded == null) {
    throw const FormatException('Captured photo could not be decoded.');
  }
  final baked = img.bakeOrientation(decoded);
  final oriented = request['mirrorInput'] == true
      ? img.flipHorizontal(baked)
      : baked;
  const maximumDetectionDimension = 1000;
  final scale = min(
    1.0,
    maximumDetectionDimension / max(oriented.width, oriented.height),
  );
  final detectionImage = scale < 1
      ? img.copyResize(
          oriented,
          width: max(1, (oriented.width * scale).round()),
          height: max(1, (oriented.height * scale).round()),
        )
      : oriented;
  final grayscale = _toGrayscale(detectionImage);
  final detectedCorners = const DocumentScannerPipeline().detect(
    grayscale,
    detectionImage.width,
    detectionImage.height,
  );
  final corners = detectedCorners == null
      ? _fallbackCorners(
          request['fallbackCorners'] as List<double>?,
          request['frameWidth'] as int? ?? 0,
          request['frameHeight'] as int? ?? 0,
          oriented.width,
          oriented.height,
        )
      : _scaleCorners(
          detectedCorners,
          oriented.width / detectionImage.width,
          oriented.height / detectionImage.height,
        );
  if (corners == null) {
    return Uint8List.fromList(img.encodeJpg(oriented, quality: 92));
  }

  final rectified = warpPerspective(oriented, corners);
  return Uint8List.fromList(img.encodeJpg(rectified, quality: 95));
}

Uint8List _toGrayscale(img.Image image) {
  final grayscale = Uint8List(image.width * image.height);
  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      grayscale[y * image.width + x] =
          (pixel.r * 77 + pixel.g * 150 + pixel.b * 29) ~/ 256;
    }
  }
  return grayscale;
}

DocumentCorners _scaleCorners(
  DocumentCorners corners,
  double scaleX,
  double scaleY,
) {
  Point<double> scale(Point<double> point) =>
      Point(point.x * scaleX, point.y * scaleY);
  return DocumentCorners(
    topLeft: scale(corners.topLeft),
    topRight: scale(corners.topRight),
    bottomRight: scale(corners.bottomRight),
    bottomLeft: scale(corners.bottomLeft),
  );
}

DocumentCorners? _fallbackCorners(
  List<double>? coordinates,
  int frameWidth,
  int frameHeight,
  int imageWidth,
  int imageHeight,
) {
  if (coordinates == null ||
      coordinates.length != 8 ||
      frameWidth <= 0 ||
      frameHeight <= 0) {
    return null;
  }
  final scaleX = (imageWidth - 1) / max(frameWidth - 1, 1);
  final scaleY = (imageHeight - 1) / max(frameHeight - 1, 1);
  Point<double> point(int index) => Point(
    (coordinates[index * 2] * scaleX).clamp(0, imageWidth - 1).toDouble(),
    (coordinates[index * 2 + 1] * scaleY).clamp(0, imageHeight - 1).toDouble(),
  );
  return DocumentCorners(
    topLeft: point(0),
    topRight: point(1),
    bottomRight: point(2),
    bottomLeft: point(3),
  );
}

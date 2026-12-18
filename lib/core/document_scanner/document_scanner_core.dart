
import 'dart:typed_data';

import 'package:nursery/core/document_scanner/document_scanner.dart';
import 'package:nursery/core/document_scanner/processing/gaussian_blur.dart';
import 'package:nursery/models/document_corners.dart';

/// Flutter-independent document detection core.
///
/// Accepts a tightly packed, row-major grayscale pixel buffer.
class DocumentScannerCore {
  const DocumentScannerCore({this.minimumComponentArea = 100});

  final int minimumComponentArea;

  DocumentCorners? detect(
    Uint8List grayscale,
    int width,
    int height, {
    int closingKernelSize = 5,
  }) {
    _validatePixelBuffer(grayscale, width, height);

    final blurred = applyGaussianBlur(grayscale, width, height);
    final gradients = detectGradients(blurred, width, height);
    final edges = applyCanny(gradients, width, height);
    final closed = morphologicalClosing(
      edges,
      width,
      height,
      kernelSize: closingKernelSize,
    );

    final contours = findContours(
      closed,
      width,
      height,
      minArea: minimumComponentArea,
    );

    final edgeCorners = findDocumentCorners(contours, width, height);
    if (edgeCorners != null) return edgeCorners;

    return _findBrightRegionCorners(grayscale, width, height);
  }

  DocumentCorners? _findBrightRegionCorners(
    Uint8List grayscale,
    int width,
    int height,
  ) {
    final histogram = Int32List(256);

    for (final value in grayscale) {
      histogram[value]++;
    }

    final total = grayscale.length;
    var totalBrightness = 0.0;

    for (var value = 0; value < histogram.length; value++) {
      totalBrightness += value * histogram[value];
    }

    var backgroundWeight = 0;
    var backgroundBrightness = 0.0;
    var bestVariance = -1.0;
    var threshold = 127;

    for (var value = 0; value < histogram.length; value++) {
      backgroundWeight += histogram[value];
      if (backgroundWeight == 0) continue;

      final foregroundWeight = total - backgroundWeight;
      if (foregroundWeight == 0) break;

      backgroundBrightness += value * histogram[value];

      final backgroundMean = backgroundBrightness / backgroundWeight;
      final foregroundMean =
          (totalBrightness - backgroundBrightness) / foregroundWeight;

      final difference = backgroundMean - foregroundMean;
      final variance =
          backgroundWeight * foregroundWeight * difference * difference;

      if (variance > bestVariance) {
        bestVariance = variance;
        threshold = value;
      }
    }

    final brightPixels = Uint8List(grayscale.length);

    for (var i = 0; i < grayscale.length; i++) {
      brightPixels[i] = grayscale[i] > threshold ? 255 : 0;
    }

    final brightContours = findContours(
      brightPixels,
      width,
      height,
      minArea: minimumComponentArea,
    );

    return findDocumentCorners(
      brightContours,
      width,
      height,
      minAreaRatio: 0.12,
    );
  }

  void _validatePixelBuffer(
    Uint8List pixels,
    int width,
    int height,
  ) {
    if (width <= 0 || height <= 0) {
      throw ArgumentError('Image dimensions must be positive.');
    }

    if (pixels.length != width * height) {
      throw ArgumentError('Image dimensions do not match pixel data.');
    }
  }
}

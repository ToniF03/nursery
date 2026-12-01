import 'dart:math';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:nursery/core/document_scanner/document_scanner.dart';
import 'package:nursery/core/document_scanner/processing/gaussian_blur.dart';
import 'package:nursery/core/document_scanner/processing/image_helper.dart';
import 'package:nursery/models/document_corners.dart';

/// Runs the CPU document detector for one camera frame.
class DocumentScannerPipeline {
  const DocumentScannerPipeline({this.minimumComponentArea = 100});

  final int minimumComponentArea;

  DocumentCorners? process(CameraImage frame) {
    final sampled = cameraImageToGrayscaleFrame(frame, maxDimension: 480);
    return processSampled(sampled);
  }

  DocumentCorners? processSampled(CameraGrayscaleFrame sampled) {
    final corners = detect(sampled.pixels, sampled.width, sampled.height);
    if (corners == null) return null;
    return _scaleCorners(
      corners,
      (sampled.sourceWidth - 1) / max(sampled.width - 1, 1),
      (sampled.sourceHeight - 1) / max(sampled.height - 1, 1),
    );
  }

  DocumentCorners? detect(
    Uint8List grayscale,
    int width,
    int height, {
    int closingKernelSize = 5,
  }) {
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
}

/// Isolate entry point for analyzing a sampled grayscale camera frame.
DocumentCorners? detectSampledDocumentFrame(Map<String, Object?> request) {
  final frame = CameraGrayscaleFrame(
    pixels: request['pixels']! as Uint8List,
    width: request['width']! as int,
    height: request['height']! as int,
    sourceWidth: request['sourceWidth']! as int,
    sourceHeight: request['sourceHeight']! as int,
  );
  return const DocumentScannerPipeline().processSampled(frame);
}

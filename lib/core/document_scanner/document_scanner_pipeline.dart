
import 'dart:math';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:nursery/core/document_scanner/document_scanner_core.dart';
import 'package:nursery/core/document_scanner/processing/image_helper.dart';
import 'package:nursery/models/document_corners.dart';

/// Runs the document detection pipeline for camera frames
/// and sampled grayscale images.
///
/// The actual image processing is delegated to [DocumentScannerCore],
/// which is independent of Flutter and camera APIs.
class DocumentScannerPipeline {
  DocumentScannerPipeline({
    int minimumComponentArea = 100,
  }) : _core = DocumentScannerCore(
          minimumComponentArea: minimumComponentArea,
        );

  final DocumentScannerCore _core;

  /// Processes a camera frame.
  ///
  /// The camera image is converted into a sampled grayscale frame
  /// before being passed to the detection core.
  DocumentCorners? process(CameraImage frame) {
    final sampled = cameraImageToGrayscaleFrame(
      frame,
      maxDimension: 480,
    );

    return processSampled(sampled);
  }

  /// Processes an already sampled grayscale frame.
  ///
  /// Detected coordinates are scaled back to the original source dimensions.
  DocumentCorners? processSampled(CameraGrayscaleFrame sampled) {
    final corners = detect(
      sampled.pixels,
      sampled.width,
      sampled.height,
    );

    if (corners == null) return null;

    return _scaleCorners(
      corners,
      (sampled.sourceWidth - 1) / max(sampled.width - 1, 1),
      (sampled.sourceHeight - 1) / max(sampled.height - 1, 1),
    );
  }

  /// Detects document corners in a grayscale image.
  ///
  /// This method delegates the actual detection to [DocumentScannerCore].
  DocumentCorners? detect(
    Uint8List grayscale,
    int width,
    int height, {
    int closingKernelSize = 5,
  }) {
    return _core.detect(
      grayscale,
      width,
      height,
      closingKernelSize: closingKernelSize,
    );
  }

  /// Scales detected coordinates to the original image dimensions.
  DocumentCorners _scaleCorners(
    DocumentCorners corners,
    double scaleX,
    double scaleY,
  ) {
    Point<double> scale(Point<double> point) {
      return Point<double>(
        point.x * scaleX,
        point.y * scaleY,
      );
    }

    return DocumentCorners(
      topLeft: scale(corners.topLeft),
      topRight: scale(corners.topRight),
      bottomRight: scale(corners.bottomRight),
      bottomLeft: scale(corners.bottomLeft),
    );
  }
}

/// Isolate entry point for analyzing a sampled grayscale camera frame.
DocumentCorners? detectSampledDocumentFrame(
  Map<String, Object?> request,
) {
  final frame = CameraGrayscaleFrame(
    pixels: request['pixels']! as Uint8List,
    width: request['width']! as int,
    height: request['height']! as int,
    sourceWidth: request['sourceWidth']! as int,
    sourceHeight: request['sourceHeight']! as int,
  );

  return DocumentScannerPipeline().processSampled(frame);
}

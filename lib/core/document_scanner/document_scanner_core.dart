import 'dart:typed_data';

import 'package:nursery/core/document_scanner/processing/contour_detector.dart';
import 'package:nursery/core/document_scanner/processing/edge_detection.dart';
import 'package:nursery/core/document_scanner/processing/gaussian_blur.dart';
import 'package:nursery/core/document_scanner/processing/quadrilateral_detector.dart';
import 'package:nursery/models/contour.dart';
import 'package:nursery/models/document_corners.dart';

/// Flutter-independent document detection core.
///
/// Accepts a tightly packed, row-major grayscale pixel buffer.
class DocumentScannerCore {
  const DocumentScannerCore({this.minimumComponentArea = 100});

  final int minimumComponentArea;

  /// Normal production entry point. Keeps the existing public API unchanged.
  DocumentCorners? detect(
    Uint8List grayscale,
    int width,
    int height, {
    int closingKernelSize = 5,
    int brightRegionClosingKernelSize = 1,
  }) {
    return _run(
      grayscale,
      width,
      height,
      closingKernelSize: closingKernelSize,
      brightRegionClosingKernelSize: brightRegionClosingKernelSize,
    ).corners;
  }

  /// Diagnostic entry point. Returns intermediate images, contour metadata,
  /// and quadrilateral candidate diagnostics.
  DocumentScannerDebugResult detectWithDebug(
    Uint8List grayscale,
    int width,
    int height, {
    int closingKernelSize = 5,
    int brightRegionClosingKernelSize = 1,
  }) {
    return _run(
      grayscale,
      width,
      height,
      closingKernelSize: closingKernelSize,
      brightRegionClosingKernelSize: brightRegionClosingKernelSize,
      includeDebug: true,
    );
  }

  DocumentScannerDebugResult _run(
    Uint8List grayscale,
    int width,
    int height, {
    required int closingKernelSize,
    required int brightRegionClosingKernelSize,
    bool includeDebug = false,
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

    final edgeContours = findContours(
      closed,
      width,
      height,
      minArea: minimumComponentArea,
    );

    final edgeQuadrilateralDebug = includeDebug
        ? findDocumentCornersWithDebug(edgeContours, width, height)
        : null;
    final edgeCorners =
        edgeQuadrilateralDebug?.corners ??
        (includeDebug
            ? null
            : findDocumentCorners(edgeContours, width, height));

    if (edgeCorners != null) {
      return DocumentScannerDebugResult(
        width: width,
        height: height,
        corners: edgeCorners,
        detectionPath: 'canny',
        stages: includeDebug
            ? {
                'grayscale': Uint8List.fromList(grayscale),
                'gaussian_blur': blurred,
                'sobel_magnitude': _scaleToByte(gradients.magnitude),
                'canny_edges': edges,
                'morphological_closing': closed,
              }
            : const {},
        edgeContours: includeDebug
            ? _summarizeContours(edgeContours, width, height)
            : const [],
        edgeContourCount: edgeContours.length,
        edgeQuadrilateralDebug: edgeQuadrilateralDebug,
      );
    }

    final fallback = _findBrightRegionResult(
      grayscale,
      width,
      height,
      brightRegionClosingKernelSize: brightRegionClosingKernelSize,
      includeDebug: includeDebug,
    );

    return DocumentScannerDebugResult(
      width: width,
      height: height,
      corners: fallback.corners,
      detectionPath: fallback.corners == null ? 'none' : 'bright_region',
      stages: includeDebug
          ? {
              'grayscale': Uint8List.fromList(grayscale),
              'gaussian_blur': blurred,
              'sobel_magnitude': _scaleToByte(gradients.magnitude),
              'canny_edges': edges,
              'morphological_closing': closed,
              'bright_region_threshold': fallback.binary!,
              'bright_region_closing': fallback.closedBinary!,
            }
          : const {},
      edgeContours: includeDebug
          ? _summarizeContours(edgeContours, width, height)
          : const [],
      edgeContourCount: edgeContours.length,
      edgeQuadrilateralDebug: edgeQuadrilateralDebug,
      fallbackThreshold: fallback.threshold,
      fallbackContourCount: fallback.contourCount,
      fallbackContours: includeDebug
          ? _summarizeContours(fallback.contours!, width, height)
          : const [],
      fallbackQuadrilateralDebug: fallback.quadrilateralDebug,
      fallbackConvexHullQuadrilateralDebug:
          fallback.convexHullQuadrilateralDebug,
      fallbackLineFittingQuadrilateralDebug:
          fallback.lineFittingQuadrilateralDebug,
    );
  }

  _BrightRegionResult _findBrightRegionResult(
    Uint8List grayscale,
    int width,
    int height, {
    required int brightRegionClosingKernelSize,
    required bool includeDebug,
  }) {
    if (brightRegionClosingKernelSize < 1 ||
        brightRegionClosingKernelSize.isEven) {
      throw ArgumentError.value(
        brightRegionClosingKernelSize,
        'brightRegionClosingKernelSize',
        'Must be a positive odd number.',
      );
    }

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

    final closedBrightPixels = morphologicalClosing(
      brightPixels,
      width,
      height,
      kernelSize: brightRegionClosingKernelSize,
    );

    final brightContours = findContours(
      closedBrightPixels,
      width,
      height,
      minArea: minimumComponentArea,
    );

    final quadrilateralDebug = includeDebug
        ? findDocumentCornersWithDebug(
            brightContours,
            width,
            height,
            minAreaRatio: 0.12,
          )
        : null;
    // Experimental only: hull-based approximation is diagnostic and does
    // not influence the production detection result.
    final convexHullQuadrilateralDebug = includeDebug
        ? findDocumentCornersFromConvexHullWithDebug(
            brightContours,
            width,
            height,
            minAreaRatio: 0.12,
          )
        : null;
    final lineFittingQuadrilateralDebug = includeDebug
        ? findDocumentCornersFromLineFittingWithDebug(
            brightContours,
            width,
            height,
            minAreaRatio: 0.12,
          )
        : null;
    final corners =
        quadrilateralDebug?.corners ??
        (includeDebug
            ? null
            : findDocumentCorners(
                brightContours,
                width,
                height,
                minAreaRatio: 0.12,
              ));

    return _BrightRegionResult(
      corners: corners,
      threshold: threshold,
      binary: includeDebug ? brightPixels : null,
      closedBinary: includeDebug ? closedBrightPixels : null,
      contours: includeDebug ? brightContours : null,
      contourCount: brightContours.length,
      quadrilateralDebug: quadrilateralDebug,
      convexHullQuadrilateralDebug: convexHullQuadrilateralDebug,
      lineFittingQuadrilateralDebug: lineFittingQuadrilateralDebug,
    );
  }

  List<DocumentContourDebugInfo> _summarizeContours(
    List<Contour> contours,
    int imageWidth,
    int imageHeight,
  ) {
    return contours.map((contour) {
      return DocumentContourDebugInfo(
        areaPixels: contour.area,
        pointCount: contour.points.length,
        minX: contour.minX,
        minY: contour.minY,
        maxX: contour.maxX,
        maxY: contour.maxY,
        width: contour.width,
        height: contour.height,
        boundingBoxArea: contour.width * contour.height,
        touchesImageBorder:
            contour.minX == 0 ||
            contour.minY == 0 ||
            contour.maxX == imageWidth - 1 ||
            contour.maxY == imageHeight - 1,
      );
    }).toList()..sort((a, b) => b.areaPixels.compareTo(a.areaPixels));
  }

  Uint8List _scaleToByte(List<int> values) {
    var maxValue = 0;
    for (final value in values) {
      if (value > maxValue) maxValue = value;
    }
    if (maxValue == 0) return Uint8List(values.length);
    return Uint8List.fromList(
      values
          .map((value) => (value * 255 / maxValue).round().clamp(0, 255))
          .toList(),
    );
  }

  void _validatePixelBuffer(Uint8List pixels, int width, int height) {
    if (width <= 0 || height <= 0) {
      throw ArgumentError('Image dimensions must be positive.');
    }
    if (pixels.length != width * height) {
      throw ArgumentError('Image dimensions do not match pixel data.');
    }
  }
}

class _BrightRegionResult {
  const _BrightRegionResult({
    required this.corners,
    required this.threshold,
    required this.binary,
    required this.closedBinary,
    required this.contours,
    required this.contourCount,
    required this.quadrilateralDebug,
    required this.convexHullQuadrilateralDebug,
    required this.lineFittingQuadrilateralDebug,
  });

  final DocumentCorners? corners;
  final int threshold;
  final Uint8List? binary;
  final Uint8List? closedBinary;
  final List<Contour>? contours;
  final int contourCount;
  final DocumentCornersDebugResult? quadrilateralDebug;
  final DocumentCornersDebugResult? convexHullQuadrilateralDebug;
  final LineFittingDebugResult? lineFittingQuadrilateralDebug;
}

class DocumentScannerDebugResult {
  const DocumentScannerDebugResult({
    required this.width,
    required this.height,
    required this.corners,
    required this.detectionPath,
    required this.stages,
    required this.edgeContours,
    required this.edgeContourCount,
    this.edgeQuadrilateralDebug,
    this.fallbackThreshold,
    this.fallbackContourCount = 0,
    this.fallbackContours = const [],
    this.fallbackQuadrilateralDebug,
    this.fallbackConvexHullQuadrilateralDebug,
    this.fallbackLineFittingQuadrilateralDebug,
  });

  final int width;
  final int height;
  final DocumentCorners? corners;

  /// "canny", "bright_region", or "none".
  final String detectionPath;

  /// Named grayscale stage buffers, each width * height bytes.
  final Map<String, Uint8List> stages;

  final int edgeContourCount;
  final List<DocumentContourDebugInfo> edgeContours;
  final DocumentCornersDebugResult? edgeQuadrilateralDebug;

  final int? fallbackThreshold;
  final int fallbackContourCount;
  final List<DocumentContourDebugInfo> fallbackContours;
  final DocumentCornersDebugResult? fallbackQuadrilateralDebug;

  /// Experimental convex-hull result. Never used by production detection.
  final DocumentCornersDebugResult? fallbackConvexHullQuadrilateralDebug;
  final LineFittingDebugResult? fallbackLineFittingQuadrilateralDebug;
}

class DocumentContourDebugInfo {
  const DocumentContourDebugInfo({
    required this.areaPixels,
    required this.pointCount,
    required this.minX,
    required this.minY,
    required this.maxX,
    required this.maxY,
    required this.width,
    required this.height,
    required this.boundingBoxArea,
    required this.touchesImageBorder,
  });

  final int areaPixels;
  final int pointCount;
  final int minX;
  final int minY;
  final int maxX;
  final int maxY;
  final int width;
  final int height;
  final int boundingBoxArea;
  final bool touchesImageBorder;

  double get fillRatio =>
      boundingBoxArea == 0 ? 0 : areaPixels / boundingBoxArea;

  Map<String, Object> toJson() => {
    'area_pixels': areaPixels,
    'point_count': pointCount,
    'bbox': [minX, minY, maxX, maxY],
    'bbox_width': width,
    'bbox_height': height,
    'bbox_area': boundingBoxArea,
    'fill_ratio': fillRatio,
    'touches_image_border': touchesImageBorder,
  };
}

import 'dart:math';

import 'package:nursery/core/document_scanner/processing/contour_simplifier.dart';
import 'package:nursery/models/contour.dart';
import 'package:nursery/models/document_corners.dart';

/// Orders four contour points clockwise, starting at the top-left.
List<Point<double>> _orderCorners(List<Point<int>> points) {
  final cx = points.map((p) => p.x).reduce((a, b) => a + b) / 4;
  final cy = points.map((p) => p.y).reduce((a, b) => a + b) / 4;
  final ordered =
      points.map((p) => Point<double>(p.x.toDouble(), p.y.toDouble())).toList()
        ..sort(
          (a, b) =>
              atan2(a.y - cy, a.x - cx).compareTo(atan2(b.y - cy, b.x - cx)),
        );

  var index = 0;
  for (var i = 1; i < 4; i++) {
    if (ordered[i].x + ordered[i].y < ordered[index].x + ordered[index].y) {
      index = i;
    }
  }
  return List.generate(4, (i) => ordered[(index + i) % 4]);
}

double _area(List<Point<double>> points) {
  var sum = 0.0;
  for (var i = 0; i < points.length; i++) {
    final a = points[i];
    final b = points[(i + 1) % points.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum.abs() / 2;
}

String? _validateQuadrilateral(
  List<Point<double>> points,
  double minSide,
) {
  var sign = 0;

  for (var i = 0; i < 4; i++) {
    final a = points[i];
    final b = points[(i + 1) % 4];
    final c = points[(i + 2) % 4];

    final cross =
        (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);

    if (cross.abs() < 0.001) {
      return 'collinear_or_degenerate_corner';
    }

    final currentSign = cross > 0 ? 1 : -1;
    if (sign != 0 && currentSign != sign) {
      return 'not_convex_or_inconsistent_winding';
    }
    sign = currentSign;

    final dx = b.x - a.x;
    final dy = b.y - a.y;
    final sideLength = sqrt(dx * dx + dy * dy);
    if (sideLength < minSide) {
      return 'side_too_short';
    }

    final previous = points[(i + 3) % 4];
    final ax = previous.x - b.x;
    final ay = previous.y - b.y;
    final bx = c.x - b.x;
    final by = c.y - b.y;

    final denominator =
        sqrt(ax * ax + ay * ay) * sqrt(bx * bx + by * by);
    if (denominator == 0) {
      return 'zero_length_side';
    }

    final cosine = ((ax * bx + ay * by) / denominator).clamp(-1.0, 1.0);
    final angle = acos(cosine) * 180 / pi;
    if (angle < 20 || angle > 160) {
      return 'angle_out_of_range';
    }
  }

  return null;
}

/// Returns the detected document corners and detailed candidate diagnostics.
///
/// The diagnostic variant uses the same candidate factors and geometric
/// acceptance rules as [findDocumentCorners].
DocumentCornersDebugResult findDocumentCornersWithDebug(
  List<Contour> contours,
  int imageWidth,
  int imageHeight, {
  double minAreaRatio = 0.05,
  double minSideRatio = 0.02,
}) {
  if (imageWidth <= 0 || imageHeight <= 0) {
    throw ArgumentError('Image dimensions must be positive.');
  }

  final minArea = imageWidth * imageHeight * minAreaRatio;
  final minSide = min(imageWidth, imageHeight) * minSideRatio;
  const factors = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];

  DocumentCorners? best;
  var bestArea = 0.0;
  final diagnostics = <QuadrilateralCandidateDebug>[];

  for (var contourIndex = 0; contourIndex < contours.length; contourIndex++) {
    final contour = contours[contourIndex];

    if (contour.points.length < 4) {
      diagnostics.add(
        QuadrilateralCandidateDebug(
          contourIndex: contourIndex,
          originalPointCount: contour.points.length,
          epsilon: null,
          simplifiedPointCount: null,
          area: null,
          corners: const [],
          accepted: false,
          reason: 'contour_has_fewer_than_four_points',
        ),
      );
      continue;
    }

    final diagonal = sqrt(
      contour.width * contour.width + contour.height * contour.height,
    );

    for (final factor in factors) {
      final epsilon = diagonal * factor;
      final simplified = simplifyClosedContour(contour.points, epsilon);

      if (simplified.length != 4) {
        diagnostics.add(
          QuadrilateralCandidateDebug(
            contourIndex: contourIndex,
            originalPointCount: contour.points.length,
            epsilon: epsilon,
            simplificationFactor: factor,
            simplifiedPointCount: simplified.length,
            area: null,
            corners: const [],
            accepted: false,
            reason: 'not_four_points_after_simplification',
          ),
        );
        continue;
      }

      final corners = _orderCorners(simplified);
      final candidateArea = _area(corners);
      final cornerData = corners
          .map((point) => <String, double>{'x': point.x, 'y': point.y})
          .toList();

      if (candidateArea < minArea) {
        diagnostics.add(
          QuadrilateralCandidateDebug(
            contourIndex: contourIndex,
            originalPointCount: contour.points.length,
            epsilon: epsilon,
            simplificationFactor: factor,
            simplifiedPointCount: simplified.length,
            area: candidateArea,
            corners: cornerData,
            accepted: false,
            reason: 'area_below_minimum',
          ),
        );
        continue;
      }

      final validationReason = _validateQuadrilateral(corners, minSide);
      if (validationReason != null) {
        diagnostics.add(
          QuadrilateralCandidateDebug(
            contourIndex: contourIndex,
            originalPointCount: contour.points.length,
            epsilon: epsilon,
            simplificationFactor: factor,
            simplifiedPointCount: simplified.length,
            area: candidateArea,
            corners: cornerData,
            accepted: false,
            reason: validationReason,
          ),
        );
        continue;
      }

      if (candidateArea <= bestArea) {
        diagnostics.add(
          QuadrilateralCandidateDebug(
            contourIndex: contourIndex,
            originalPointCount: contour.points.length,
            epsilon: epsilon,
            simplificationFactor: factor,
            simplifiedPointCount: simplified.length,
            area: candidateArea,
            corners: cornerData,
            accepted: false,
            reason: 'valid_but_not_larger_than_current_best',
          ),
        );
        continue;
      }

      bestArea = candidateArea;
      best = DocumentCorners(
        topLeft: corners[0],
        topRight: corners[1],
        bottomRight: corners[2],
        bottomLeft: corners[3],
      );

      diagnostics.add(
        QuadrilateralCandidateDebug(
          contourIndex: contourIndex,
          originalPointCount: contour.points.length,
          epsilon: epsilon,
          simplificationFactor: factor,
          simplifiedPointCount: simplified.length,
          area: candidateArea,
          corners: cornerData,
          accepted: true,
          reason: 'new_best_candidate',
        ),
      );
    }
  }

  return DocumentCornersDebugResult(
    corners: best,
    candidates: diagnostics,
    minimumArea: minArea,
    minimumSideLength: minSide,
  );
}

/// Backwards-compatible production API.
DocumentCorners? findDocumentCorners(
  List<Contour> contours,
  int imageWidth,
  int imageHeight, {
  double minAreaRatio = 0.05,
  double minSideRatio = 0.02,
}) {
  return findDocumentCornersWithDebug(
    contours,
    imageWidth,
    imageHeight,
    minAreaRatio: minAreaRatio,
    minSideRatio: minSideRatio,
  ).corners;
}

class DocumentCornersDebugResult {
  const DocumentCornersDebugResult({
    required this.corners,
    required this.candidates,
    required this.minimumArea,
    required this.minimumSideLength,
  });

  final DocumentCorners? corners;
  final List<QuadrilateralCandidateDebug> candidates;
  final double minimumArea;
  final double minimumSideLength;

  Map<String, Object?> toJson() => {
        'detected': corners != null,
        'minimum_area': minimumArea,
        'minimum_side_length': minimumSideLength,
        'candidate_count': candidates.length,
        'accepted_candidate_count':
            candidates.where((candidate) => candidate.accepted).length,
        'corners': corners == null
            ? null
            : {
                'top_left': {
                  'x': corners!.topLeft.x,
                  'y': corners!.topLeft.y,
                },
                'top_right': {
                  'x': corners!.topRight.x,
                  'y': corners!.topRight.y,
                },
                'bottom_right': {
                  'x': corners!.bottomRight.x,
                  'y': corners!.bottomRight.y,
                },
                'bottom_left': {
                  'x': corners!.bottomLeft.x,
                  'y': corners!.bottomLeft.y,
                },
              },
        'candidates': candidates.map((candidate) => candidate.toJson()).toList(),
      };
}

class QuadrilateralCandidateDebug {
  const QuadrilateralCandidateDebug({
    required this.contourIndex,
    required this.originalPointCount,
    required this.epsilon,
    this.simplificationFactor,
    required this.simplifiedPointCount,
    required this.area,
    required this.corners,
    required this.accepted,
    required this.reason,
  });

  final int contourIndex;
  final int originalPointCount;
  final double? epsilon;
  final double? simplificationFactor;
  final int? simplifiedPointCount;
  final double? area;
  final List<Map<String, double>> corners;
  final bool accepted;
  final String reason;

  Map<String, Object?> toJson() => {
        'contour_index': contourIndex,
        'original_point_count': originalPointCount,
        'epsilon': epsilon,
        'simplification_factor': simplificationFactor,
        'simplified_point_count': simplifiedPointCount,
        'area': area,
        'corners': corners,
        'accepted': accepted,
        'reason': reason,
      };
}

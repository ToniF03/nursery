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

String? _validateQuadrilateral(List<Point<double>> points, double minSide) {
  var sign = 0;

  for (var i = 0; i < 4; i++) {
    final a = points[i];
    final b = points[(i + 1) % 4];
    final c = points[(i + 2) % 4];

    final cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);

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

    final denominator = sqrt(ax * ax + ay * ay) * sqrt(bx * bx + by * by);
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
  List<double>? simplificationFactors,
}) {
  if (imageWidth <= 0 || imageHeight <= 0) {
    throw ArgumentError('Image dimensions must be positive.');
  }

  final minArea = imageWidth * imageHeight * minAreaRatio;
  final minSide = min(imageWidth, imageHeight) * minSideRatio;
  final factors =
      simplificationFactors ??
      const [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];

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
    'accepted_candidate_count': candidates
        .where((candidate) => candidate.accepted)
        .length,
    'corners': corners == null
        ? null
        : {
            'top_left': {'x': corners!.topLeft.x, 'y': corners!.topLeft.y},
            'top_right': {'x': corners!.topRight.x, 'y': corners!.topRight.y},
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

/// Experimental alternative: compute a convex hull before Douglas-Peucker.
///
/// This deliberately does not replace [findDocumentCornersWithDebug].
/// It is intended for diagnostics on irregular page contours.
DocumentCornersDebugResult findDocumentCornersFromConvexHullWithDebug(
  List<Contour> contours,
  int imageWidth,
  int imageHeight, {
  double minAreaRatio = 0.05,
  double minSideRatio = 0.02,
}) {
  final hullContours = <Contour>[];

  for (final contour in contours) {
    if (contour.points.length < 3) continue;

    final hull = _convexHull(contour.points);
    if (hull.length < 4) continue;

    final xs = hull.map((point) => point.x);
    final ys = hull.map((point) => point.y);
    hullContours.add(
      Contour(
        points: hull,
        area: contour.area,
        minX: xs.reduce(min),
        minY: ys.reduce(min),
        maxX: xs.reduce(max),
        maxY: ys.reduce(max),
      ),
    );
  }

  return findDocumentCornersWithDebug(
    hullContours,
    imageWidth,
    imageHeight,
    minAreaRatio: minAreaRatio,
    minSideRatio: minSideRatio,
    // Dense bounded sweep for the experimental hull path only.
    simplificationFactors: List<double>.generate(
      130,
      (index) => (71 + index) / 1000,
    ),
  );
}

/// Andrew's monotonic-chain algorithm. Returns a non-self-intersecting hull
/// without a duplicated closing point, in counter-clockwise order.
List<Point<int>> _convexHull(List<Point<int>> input) {
  final points = input.toSet().toList()
    ..sort((a, b) {
      final xOrder = a.x.compareTo(b.x);
      return xOrder != 0 ? xOrder : a.y.compareTo(b.y);
    });

  if (points.length <= 1) return points;

  int cross(Point<int> origin, Point<int> a, Point<int> b) {
    return (a.x - origin.x) * (b.y - origin.y) -
        (a.y - origin.y) * (b.x - origin.x);
  }

  final lower = <Point<int>>[];
  for (final point in points) {
    while (lower.length >= 2 &&
        cross(lower[lower.length - 2], lower.last, point) <= 0) {
      lower.removeLast();
    }
    lower.add(point);
  }

  final upper = <Point<int>>[];
  for (final point in points.reversed) {
    while (upper.length >= 2 &&
        cross(upper[upper.length - 2], upper.last, point) <= 0) {
      upper.removeLast();
    }
    upper.add(point);
  }

  lower.removeLast();
  upper.removeLast();
  return [...lower, ...upper];
}

/// Diagnostic result for a four-line fit over a convex contour hull.
class LineFittingDebugResult {
  const LineFittingDebugResult({
    required this.corners,
    required this.lines,
    required this.sideMetrics,
    required this.hullPointCount,
    required this.rmsError,
    required this.qualityScore,
    required this.candidateCount,
    required this.rejectionReason,
  });

  final DocumentCorners? corners;
  final List<Map<String, double>> lines;
  final List<Map<String, Object?>> sideMetrics;
  final int hullPointCount;
  final double? rmsError;

  /// Experimental, uncalibrated score in [0, 100]. Higher is better.
  final double? qualityScore;
  final int candidateCount;
  final String? rejectionReason;

  Map<String, Object?> toJson() => {
    'detected': corners != null,
    'hull_point_count': hullPointCount,
    'candidate_count': candidateCount,
    'rms_error': rmsError,
    'quality_score': qualityScore,
    'rejection_reason': rejectionReason,
    'lines': lines,
    'side_metrics': sideMetrics,
    'corners': corners?.points.map((p) => {'x': p.x, 'y': p.y}).toList(),
  };
}

class _FittedLine {
  const _FittedLine(this.a, this.b, this.c, this.rms);
  // a*x + b*y + c = 0, with (a,b) normalized.
  final double a;
  final double b;
  final double c;
  final double rms;
}

_FittedLine? _fitTlsLine(List<Point<int>> points) {
  if (points.length < 2) return null;
  final mx = points.fold<double>(0, (v, p) => v + p.x) / points.length;
  final my = points.fold<double>(0, (v, p) => v + p.y) / points.length;
  var xx = 0.0, yy = 0.0, xy = 0.0;
  for (final p in points) {
    final dx = p.x - mx, dy = p.y - my;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  final theta = 0.5 * atan2(2 * xy, xx - yy);
  // Direction=(cos(theta), sin(theta)); normal=(-sin, cos).
  final a = -sin(theta), b = cos(theta);
  final c = -(a * mx + b * my);
  var squared = 0.0;
  for (final p in points) {
    final d = a * p.x + b * p.y + c;
    squared += d * d;
  }
  return _FittedLine(a, b, c, sqrt(squared / points.length));
}

Point<double>? _intersectLines(_FittedLine first, _FittedLine second) {
  final determinant = first.a * second.b - second.a * first.b;
  if (determinant.abs() < 1e-6) return null;
  final x = (first.b * second.c - second.b * first.c) / determinant;
  final y = (first.c * second.a - second.c * first.a) / determinant;
  if (!x.isFinite || !y.isFinite) return null;
  return Point<double>(x, y);
}

double _polygonAreaDouble(List<Point<double>> points) => _area(points);

/// Fits four TLS lines to four contiguous arcs of the convex hull.
///
/// It enumerates cyclic four-way partitions of the hull and selects the
/// geometrically valid quadrilateral with the lowest mean line-fit error.
/// Diagnostic only: this function does not alter production detection.
LineFittingDebugResult findDocumentCornersFromLineFittingWithDebug(
  List<Contour> contours,
  int imageWidth,
  int imageHeight, {
  double minAreaRatio = 0.12,
  double minSideRatio = 0.02,
  double inlierDistanceRatio = 0.005,
}) {
  final minArea = imageWidth * imageHeight * minAreaRatio;
  final minSide = min(imageWidth, imageHeight) * minSideRatio;
  final inlierDistance = max(
    2.0,
    min(imageWidth, imageHeight) * inlierDistanceRatio,
  );
  var bestCorners = <Point<double>>[];
  var bestLines = <_FittedLine>[];
  var bestSideMetrics = <Map<String, Object?>>[];
  var bestRms = double.infinity;
  var bestQualityCost = double.infinity;
  var bestQualityScore = 0.0;
  var candidateCount = 0;
  var bestHullCount = 0;
  var sawAreaCandidate = false;
  var sawGeometryCandidate = false;

  for (final contour in contours) {
    if (contour.points.length < 4) continue;
    final hull = _convexHull(contour.points);
    final n = hull.length;
    if (n < 4) continue;

    // Four contiguous arcs form the support groups for the four sides.
    for (var i = 0; i < n - 3; i++) {
      for (var j = i + 1; j < n - 2; j++) {
        for (var k = j + 1; k < n - 1; k++) {
          for (var l = k + 1; l < n; l++) {
            final groups = <List<Point<int>>>[
              hull.sublist(i, j + 1),
              hull.sublist(j, k + 1),
              hull.sublist(k, l + 1),
              [...hull.sublist(l), ...hull.sublist(0, i + 1)],
            ];
            if (groups.any((g) => g.length < 2)) continue;
            final lines = groups.map(_fitTlsLine).toList();
            if (lines.any((line) => line == null)) continue;
            final fitted = lines.cast<_FittedLine>();
            final corners = <Point<double>>[];
            var validIntersections = true;
            for (var side = 0; side < 4; side++) {
              final point = _intersectLines(
                fitted[(side + 3) % 4],
                fitted[side],
              );
              if (point == null) {
                validIntersections = false;
                break;
              }
              corners.add(point);
            }
            if (!validIntersections) continue;
            candidateCount++;
            final ordered = _orderDoubleCorners(corners);
            final area = _polygonAreaDouble(ordered);
            if (area < minArea) continue;
            sawAreaCandidate = true;
            if (_validateQuadrilateral(ordered, minSide) != null) continue;
            if (ordered.any(
              (p) =>
                  p.x < -imageWidth * 0.15 ||
                  p.x > imageWidth * 1.15 ||
                  p.y < -imageHeight * 0.15 ||
                  p.y > imageHeight * 1.15,
            )) {
              continue;
            }
            sawGeometryCandidate = true;

            final sideMetrics = <Map<String, Object?>>[];
            var normalizedRmsSum = 0.0;
            var inlierRatioSum = 0.0;
            var coverageSum = 0.0;
            var minInlierRatio = 1.0;
            var maxNormalizedRms = 0.0;
            var validMetrics = true;

            for (var side = 0; side < 4; side++) {
              final line = fitted[side];
              final group = groups[side];
              // Keep the original intersection order: line/group `side`
              // connects these adjacent intersections before display ordering.
              final startPoint = corners[side];
              final endPoint = corners[(side + 1) % 4];
              final dx = endPoint.x - startPoint.x;
              final dy = endPoint.y - startPoint.y;
              final sideLength = sqrt(dx * dx + dy * dy);
              if (sideLength <= 1e-6) {
                validMetrics = false;
                break;
              }
              final normalizedRms = line.rms / sideLength;
              final inliers = group
                  .where(
                    (point) =>
                        (line.a * point.x + line.b * point.y + line.c).abs() <=
                        inlierDistance,
                  )
                  .length;
              final inlierRatio = inliers / group.length;
              final directionX = -line.b;
              final directionY = line.a;
              final projections = group
                  .map((point) => point.x * directionX + point.y * directionY)
                  .toList();
              projections.sort();
              final projectedSpan = projections.last - projections.first;
              final coverage = (projectedSpan / sideLength)
                  .clamp(0.0, 1.5)
                  .toDouble();

              normalizedRmsSum += normalizedRms;
              inlierRatioSum += inlierRatio;
              coverageSum += coverage;
              minInlierRatio = min(minInlierRatio, inlierRatio);
              maxNormalizedRms = max(maxNormalizedRms, normalizedRms);
              sideMetrics.add({
                'side': side,
                'point_count': group.length,
                'rms_px': line.rms,
                'normalized_rms': normalizedRms,
                'inlier_count': inliers,
                'inlier_ratio': inlierRatio,
                'inlier_distance_px': inlierDistance,
                'hull_coverage': coverage,
                'side_length_px': sideLength,
              });
            }
            if (!validMetrics) continue;

            final meanNormalizedRms = normalizedRmsSum / 4;
            final meanInlierRatio = inlierRatioSum / 4;
            final meanCoverage = coverageSum / 4;
            // Deliberately transparent heuristic, not yet calibrated against a dataset.
            // A weak single side is penalized separately from the mean quality.
            final qualityCost =
                meanNormalizedRms +
                maxNormalizedRms * 0.5 +
                (1 - minInlierRatio) * 0.05 +
                (1 - meanCoverage.clamp(0.0, 1.0)) * 0.05;
            final qualityScore = (100 / (1 + qualityCost * 100))
                .clamp(0.0, 100.0)
                .toDouble();
            final rms = fitted.fold<double>(0, (v, line) => v + line.rms) / 4;

            if (qualityCost < bestQualityCost) {
              bestQualityCost = qualityCost;
              bestQualityScore = qualityScore;
              bestRms = rms;
              bestCorners = ordered;
              bestLines = fitted;
              bestSideMetrics = sideMetrics;
              bestHullCount = n;
            }
          }
        }
      }
    }
  }

  DocumentCorners? result;
  if (bestCorners.length == 4) {
    result = DocumentCorners(
      topLeft: bestCorners[0],
      topRight: bestCorners[1],
      bottomRight: bestCorners[2],
      bottomLeft: bestCorners[3],
    );
  }
  return LineFittingDebugResult(
    corners: result,
    lines: bestLines
        .map((line) => {'a': line.a, 'b': line.b, 'c': line.c, 'rms': line.rms})
        .toList(),
    sideMetrics: bestSideMetrics,
    hullPointCount: bestHullCount,
    rmsError: bestRms.isFinite ? bestRms : null,
    qualityScore: result != null ? bestQualityScore : null,
    candidateCount: candidateCount,
    rejectionReason: result != null
        ? null
        : (candidateCount == 0
              ? 'no_line_intersections'
              : (!sawAreaCandidate
                    ? 'all_candidates_below_minimum_area'
                    : (!sawGeometryCandidate
                          ? 'all_candidates_failed_geometry_validation'
                          : 'no_candidate_with_valid_side_metrics'))),
  );
}

List<Point<double>> _orderDoubleCorners(List<Point<double>> points) {
  final cx = points.fold<double>(0, (v, p) => v + p.x) / points.length;
  final cy = points.fold<double>(0, (v, p) => v + p.y) / points.length;
  final ordered = [...points]
    ..sort(
      (a, b) => atan2(a.y - cy, a.x - cx).compareTo(atan2(b.y - cy, b.x - cx)),
    );
  var start = 0;
  for (var i = 1; i < ordered.length; i++) {
    if (ordered[i].x + ordered[i].y < ordered[start].x + ordered[start].y) {
      start = i;
    }
  }
  return List.generate(4, (i) => ordered[(start + i) % 4]);
}

import 'dart:math';

import 'package:nursery/core/document_scanner/processing/contour_simplifier.dart';
import 'package:nursery/models/contour.dart';
import 'package:nursery/models/document_corners.dart';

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

double _area(List<Point<double>> p) {
  var sum = 0.0;
  for (var i = 0; i < p.length; i++) {
    final a = p[i];
    final b = p[(i + 1) % p.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum.abs() / 2;
}

bool _valid(List<Point<double>> p, double minSide) {
  var sign = 0;
  for (var i = 0; i < 4; i++) {
    final a = p[i];
    final b = p[(i + 1) % 4];
    final c = p[(i + 2) % 4];
    final cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (cross.abs() < 0.001 || (sign != 0 && (cross > 0 ? 1 : -1) != sign)) {
      return false;
    }
    sign = cross > 0 ? 1 : -1;
    final dx = b.x - a.x;
    final dy = b.y - a.y;
    if (sqrt(dx * dx + dy * dy) < minSide) return false;
    final prev = p[(i + 3) % 4];
    final ax = prev.x - b.x;
    final ay = prev.y - b.y;
    final bx = c.x - b.x;
    final by = c.y - b.y;
    final angle =
        acos(
          ((ax * bx + ay * by) /
                  (sqrt(ax * ax + ay * ay) * sqrt(bx * bx + by * by)))
              .clamp(-1.0, 1.0),
        ) *
        180 /
        pi;
    if (angle < 20 || angle > 160) return false;
  }
  return true;
}

DocumentCorners? findDocumentCorners(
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
  DocumentCorners? best;
  var bestArea = 0.0;
  const factors = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
  for (final contour in contours) {
    if (contour.points.length < 4) continue;
    final diagonal = sqrt(
      contour.width * contour.width + contour.height * contour.height,
    );
    for (final factor in factors) {
      final simplified = simplifyClosedContour(
        contour.points,
        diagonal * factor,
      );
      if (simplified.length != 4) continue;
      final corners = _orderCorners(simplified);
      final area = _area(corners);
      if (area < minArea || area <= bestArea || !_valid(corners, minSide)) {
        continue;
      }
      bestArea = area;
      best = DocumentCorners(
        topLeft: corners[0],
        topRight: corners[1],
        bottomRight: corners[2],
        bottomLeft: corners[3],
      );
    }
  }
  return best;
}

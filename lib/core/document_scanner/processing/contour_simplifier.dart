import 'dart:math';

double _distanceToLine(Point<int> point, Point<int> start, Point<int> end) {
  final dx = end.x - start.x;
  final dy = end.y - start.y;
  final length = sqrt(dx * dx + dy * dy);
  if (length == 0) {
    return sqrt(pow(point.x - start.x, 2) + pow(point.y - start.y, 2));
  }
  return (dx * (start.y - point.y) - (start.x - point.x) * dy).abs() / length;
}

List<Point<int>> douglasPeucker(List<Point<int>> points, double epsilon) {
  if (epsilon < 0 || !epsilon.isFinite) {
    throw ArgumentError.value(epsilon, 'epsilon');
  }
  if (points.length <= 2) return List.of(points);
  var maxDistance = 0.0;
  var maxIndex = 0;
  for (var i = 1; i < points.length - 1; i++) {
    final distance = _distanceToLine(points[i], points.first, points.last);
    if (distance > maxDistance) {
      maxDistance = distance;
      maxIndex = i;
    }
  }
  if (maxDistance <= epsilon) return [points.first, points.last];
  final left = douglasPeucker(points.sublist(0, maxIndex + 1), epsilon);
  final right = douglasPeucker(points.sublist(maxIndex), epsilon);
  return [...left.take(left.length - 1), ...right];
}

List<Point<int>> simplifyClosedContour(
  List<Point<int>> points,
  double epsilon,
) {
  final contour = List<Point<int>>.of(points);
  if (contour.length > 1 && contour.first == contour.last) {
    contour.removeLast();
  }
  if (contour.length <= 3) return contour;

  var anchorIndex = 0;
  for (var i = 1; i < contour.length; i++) {
    final candidate = contour[i];
    final anchor = contour[anchorIndex];
    if (candidate.x + candidate.y < anchor.x + anchor.y) {
      anchorIndex = i;
    }
  }
  final anchoredContour = [
    ...contour.sublist(anchorIndex),
    ...contour.sublist(0, anchorIndex),
  ];

  final first = anchoredContour.first;
  var farthest = 0;
  var maxDistance = -1;
  for (var i = 1; i < anchoredContour.length; i++) {
    final dx = anchoredContour[i].x - first.x;
    final dy = anchoredContour[i].y - first.y;
    final distance = dx * dx + dy * dy;
    if (distance > maxDistance) {
      maxDistance = distance;
      farthest = i;
    }
  }
  final a = douglasPeucker(anchoredContour.sublist(0, farthest + 1), epsilon);
  final b = douglasPeucker([
    ...anchoredContour.sublist(farthest),
    first,
  ], epsilon);
  return [...a.take(a.length - 1), ...b.take(b.length - 1)];
}

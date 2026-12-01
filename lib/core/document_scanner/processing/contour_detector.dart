import 'dart:math';
import 'dart:typed_data';

import 'package:nursery/core/document_scanner/processing/image_helper.dart';
import 'package:nursery/models/contour.dart';

List<Contour> findContours(
  Uint8List pixels,
  int width,
  int height, {
  int minArea = 20,
}) {
  validatePixelBuffer(pixels, width, height);
  if (minArea < 1) {
    throw ArgumentError.value(minArea, 'minArea');
  }
  final labels = Int32List(pixels.length);
  final queue = Int32List(pixels.length);
  final contours = <Contour>[];
  var nextComponentId = 0;
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final start = y * width + x;
      if (pixels[start] == 0 || labels[start] != 0) continue;
      final componentId = ++nextComponentId;
      var head = 0;
      var tail = 0;
      queue[tail++] = start;
      labels[start] = componentId;
      var minX = x;
      var maxX = x;
      var minY = y;
      var maxY = y;
      while (head < tail) {
        final index = queue[head++];
        final cx = index % width;
        final cy = index ~/ width;
        minX = min(minX, cx);
        maxX = max(maxX, cx);
        minY = min(minY, cy);
        maxY = max(maxY, cy);
        for (var dy = -1; dy <= 1; dy++) {
          for (var dx = -1; dx <= 1; dx++) {
            final nx = cx + dx;
            final ny = cy + dy;
            if ((dx == 0 && dy == 0) ||
                nx < 0 ||
                nx >= width ||
                ny < 0 ||
                ny >= height) {
              continue;
            }
            final neighbor = ny * width + nx;
            if (pixels[neighbor] == 0 || labels[neighbor] != 0) continue;
            labels[neighbor] = componentId;
            queue[tail++] = neighbor;
          }
        }
      }
      if (tail < minArea) continue;
      final points = _traceBoundary(
        labels,
        width,
        height,
        start,
        componentId,
        tail,
      );
      if (points.length < 3) continue;
      contours.add(
        Contour(
          points: points,
          area: tail,
          minX: minX,
          minY: minY,
          maxX: maxX,
          maxY: maxY,
        ),
      );
    }
  }
  return contours;
}

List<Point<int>> _traceBoundary(
  Int32List labels,
  int width,
  int height,
  int startIndex,
  int componentId,
  int area,
) {
  const directions = [
    Point(0, -1),
    Point(1, -1),
    Point(1, 0),
    Point(1, 1),
    Point(0, 1),
    Point(-1, 1),
    Point(-1, 0),
    Point(-1, -1),
  ];
  final start = Point(startIndex % width, startIndex ~/ width);
  var current = start;
  var backtrack = Point(start.x - 1, start.y);
  Point<int>? firstNext;
  final points = <Point<int>>[];
  for (var iteration = 0; iteration < area * 8 + 8; iteration++) {
    final backIndex = directions.indexWhere(
      (d) => d.x == backtrack.x - current.x && d.y == backtrack.y - current.y,
    );
    if (backIndex < 0) break;
    Point<int>? next;
    Point<int>? nextBacktrack;
    for (var step = 1; step <= 8; step++) {
      final directionIndex = (backIndex + step) % 8;
      final d = directions[directionIndex];
      final candidate = Point(current.x + d.x, current.y + d.y);
      if (candidate.x < 0 ||
          candidate.x >= width ||
          candidate.y < 0 ||
          candidate.y >= height ||
          labels[candidate.y * width + candidate.x] != componentId) {
        continue;
      }
      next = candidate;
      final previous = directions[(directionIndex + 7) % 8];
      nextBacktrack = Point(current.x + previous.x, current.y + previous.y);
      break;
    }
    if (next == null || nextBacktrack == null) {
      if (points.isEmpty) {
        points.add(start);
      }
      break;
    }
    if (firstNext == null) {
      firstNext = next;
    } else if (current == start && next == firstNext) {
      break;
    }
    points.add(current);
    backtrack = nextBacktrack;
    current = next;
  }
  return points;
}

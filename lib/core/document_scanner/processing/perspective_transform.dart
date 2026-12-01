import 'dart:math';

import 'package:image/image.dart' as img;
import 'package:nursery/models/document_corners.dart';

/// Calculates a 3x3 homography matrix from four point pairs.
///
/// [source] contains the four points in the original image.
/// [destination] contains their corresponding target positions.
///
/// Both lists must use the same point ordering:
/// topLeft, topRight, bottomRight, bottomLeft.
///
/// Returns a row-major 3x3 matrix with h[8] = 1.
List<double> calculateHomography(
  List<Point<double>> source,
  List<Point<double>> destination,
) {
  if (source.length != 4 || destination.length != 4) {
    throw ArgumentError(
      'Exactly four source and destination points are required.',
    );
  }

  // Eight equations with eight unknowns.
  // The ninth matrix coefficient is fixed to 1.
  final matrix = List.generate(8, (_) => List<double>.filled(9, 0));

  for (var i = 0; i < 4; i++) {
    final x = source[i].x;
    final y = source[i].y;

    final u = destination[i].x;
    final v = destination[i].y;

    if (![x, y, u, v].every((value) => value.isFinite)) {
      throw ArgumentError('Point coordinates must be finite.');
    }

    final row = i * 2;

    // Equation for destination X coordinate.
    matrix[row][0] = x;
    matrix[row][1] = y;
    matrix[row][2] = 1;
    matrix[row][6] = -u * x;
    matrix[row][7] = -u * y;
    matrix[row][8] = u;

    // Equation for destination Y coordinate.
    matrix[row + 1][3] = x;
    matrix[row + 1][4] = y;
    matrix[row + 1][5] = 1;
    matrix[row + 1][6] = -v * x;
    matrix[row + 1][7] = -v * y;
    matrix[row + 1][8] = v;
  }

  final solution = _solveLinearSystem(matrix);

  return [...solution, 1.0];
}

/// Warps an image so the document corners become a rectangular image.
img.Image warpPerspective(img.Image source, DocumentCorners corners) {
  final points = corners.points;
  final outputWidth = max(
    _distance(points[0], points[1]),
    _distance(points[3], points[2]),
  ).round().clamp(1, 3000);
  final outputHeight = max(
    _distance(points[0], points[3]),
    _distance(points[1], points[2]),
  ).round().clamp(1, 3000);

  final destination = <Point<double>>[
    const Point(0, 0),
    Point(outputWidth - 1, 0),
    Point(outputWidth - 1, outputHeight - 1),
    Point(0, outputHeight - 1),
  ];
  final inverse = calculateHomography(destination, points);
  final output = img.Image(width: outputWidth, height: outputHeight);

  for (var y = 0; y < outputHeight; y++) {
    for (var x = 0; x < outputWidth; x++) {
      final denominator = inverse[6] * x + inverse[7] * y + inverse[8];
      if (denominator.abs() < 1e-10) continue;
      final sourceX =
          (inverse[0] * x + inverse[1] * y + inverse[2]) / denominator;
      final sourceY =
          (inverse[3] * x + inverse[4] * y + inverse[5]) / denominator;
      if (sourceX < 0 ||
          sourceX > source.width - 1 ||
          sourceY < 0 ||
          sourceY > source.height - 1) {
        continue;
      }
      _sampleBilinear(source, output, x, y, sourceX, sourceY);
    }
  }
  return output;
}

double _distance(Point<double> a, Point<double> b) {
  final dx = b.x - a.x;
  final dy = b.y - a.y;
  return sqrt(dx * dx + dy * dy);
}

void _sampleBilinear(
  img.Image source,
  img.Image destination,
  int x,
  int y,
  double sourceX,
  double sourceY,
) {
  final x0 = sourceX.floor();
  final y0 = sourceY.floor();
  final x1 = min(x0 + 1, source.width - 1);
  final y1 = min(y0 + 1, source.height - 1);
  final weightX = sourceX - x0;
  final weightY = sourceY - y0;
  final topLeft = source.getPixel(x0, y0);
  final topRight = source.getPixel(x1, y0);
  final bottomLeft = source.getPixel(x0, y1);
  final bottomRight = source.getPixel(x1, y1);

  int interpolate(num tl, num tr, num bl, num br) =>
      (tl * (1 - weightX) * (1 - weightY) +
              tr * weightX * (1 - weightY) +
              bl * (1 - weightX) * weightY +
              br * weightX * weightY)
          .round()
          .clamp(0, 255);

  destination.setPixelRgb(
    x,
    y,
    interpolate(topLeft.r, topRight.r, bottomLeft.r, bottomRight.r),
    interpolate(topLeft.g, topRight.g, bottomLeft.g, bottomRight.g),
    interpolate(topLeft.b, topRight.b, bottomLeft.b, bottomRight.b),
  );
}

/// Solves an 8x8 linear system using Gaussian elimination
/// with partial pivoting.
///
/// The last column contains the right-hand side.
List<double> _solveLinearSystem(List<List<double>> matrix) {
  const size = 8;
  const epsilon = 1e-10;

  for (var column = 0; column < size; column++) {
    // Find the row with the largest absolute pivot.
    var pivotRow = column;

    for (var row = column + 1; row < size; row++) {
      if (matrix[row][column].abs() > matrix[pivotRow][column].abs()) {
        pivotRow = row;
      }
    }

    // Reject singular or numerically unstable systems.
    if (matrix[pivotRow][column].abs() < epsilon) {
      throw ArgumentError(
        'Cannot calculate homography: '
        'source or destination points are degenerate.',
      );
    }

    // Swap rows if necessary.
    if (pivotRow != column) {
      final temporary = matrix[column];
      matrix[column] = matrix[pivotRow];
      matrix[pivotRow] = temporary;
    }

    // Normalize pivot row.
    final pivot = matrix[column][column];

    for (var j = column; j <= size; j++) {
      matrix[column][j] /= pivot;
    }

    // Eliminate this column in all other rows.
    for (var row = 0; row < size; row++) {
      if (row == column) continue;

      final factor = matrix[row][column];

      for (var j = column; j <= size; j++) {
        matrix[row][j] -= factor * matrix[column][j];
      }
    }
  }

  // Extract the solution from the augmented column.
  return List.generate(size, (row) => matrix[row][size]);
}

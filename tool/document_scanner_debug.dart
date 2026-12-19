import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/document_scanner_core.dart';
import 'package:nursery/core/document_scanner/processing/contour_detector.dart';
import 'package:nursery/core/document_scanner/processing/contour_simplifier.dart';

/// Detailed, read-only diagnostics for document-scanner geometry.
///
/// Adds:
/// - raw fallback contours and their convex hull points,
/// - Douglas-Peucker simplification samples for the selected hull,
/// - nearest fitted-line assignment and point-to-line residuals,
/// - per-line residual summaries.
///
/// This runner does not change production detection behaviour.
Future<void> main(List<String> args) async {
  final options = _parseArgs(args);
  final dataset = Directory(options['dataset']!);
  final split = options['split']!;
  final brightKernel = int.parse(options['bright-kernel']!);
  final ids = options['ids']!
      .split(',')
      .map((value) => value.trim())
      .where((value) => value.isNotEmpty)
      .toSet();

  final manifest = File(
    '${dataset.path}${Platform.pathSeparator}documents_$split.jsonl',
  );
  if (!await manifest.exists()) {
    stderr.writeln('Manifest not found: ${manifest.path}');
    exitCode = 2;
    return;
  }

  final output = Directory(
    options['output'] ??
        '${dataset.path}${Platform.pathSeparator}scanner_debug_detailed',
  );
  await output.create(recursive: true);

  final documents = await manifest.readAsLines();
  const scanner = DocumentScannerCore();

  var processed = 0;
  for (final line in documents) {
    if (line.trim().isEmpty) continue;
    final document = jsonDecode(line) as Map<String, dynamic>;
    final id = document['document_id'] as String;
    if (!ids.contains(id)) continue;

    final relative = (document['image'] as String).replaceAll(
      '/',
      Platform.pathSeparator,
    );
    final imageFile = File(
      '${dataset.path}${Platform.pathSeparator}$relative',
    );
    if (!await imageFile.exists()) {
      stderr.writeln('Missing image for $id: ${imageFile.path}');
      continue;
    }

    final decoded = img.decodeImage(await imageFile.readAsBytes());
    if (decoded == null) {
      stderr.writeln('Could not decode image for $id');
      continue;
    }

    final oriented = img.bakeOrientation(decoded);
    const maxDimension = 1000;
    final scale = min(
      1.0,
      maxDimension / max(oriented.width, oriented.height),
    );
    final detectionImage = scale < 1
        ? img.copyResize(
            oriented,
            width: max(1, (oriented.width * scale).round()),
            height: max(1, (oriented.height * scale).round()),
          )
        : oriented;

    final gray = _toGrayscale(detectionImage);
    final result = scanner.detectWithDebug(
      gray,
      detectionImage.width,
      detectionImage.height,
      brightRegionClosingKernelSize: brightKernel,
    );

    final transform = document['transform'] as Map<String, dynamic>?;
    final docOut = Directory(
      '${output.path}${Platform.pathSeparator}$id',
    );
    await docOut.create(recursive: true);

    for (final entry in result.stages.entries) {
      final stageImage = img.Image(
        width: result.width,
        height: result.height,
      );
      for (var y = 0; y < result.height; y++) {
        for (var x = 0; x < result.width; x++) {
          final value = entry.value[y * result.width + x];
          stageImage.setPixelRgb(x, y, value, value, value);
        }
      }
      await File(
        '${docOut.path}${Platform.pathSeparator}${entry.key}.png',
      ).writeAsBytes(img.encodePng(stageImage));
    }

    // DocumentScannerDebugResult intentionally exposes contour summaries only.
    // Reconstruct the actual contours from the already-produced binary stage.
    final fallbackContourGeometry = findContours(
      result.stages['bright_region_closing']!,
      result.width,
      result.height,
    );
    fallbackContourGeometry.sort((a, b) => b.area.compareTo(a.area));
    final fallbackContours = result.fallbackContours;
    final hullDiagnostics = <Map<String, Object?>>[];
    for (var index = 0; index < fallbackContourGeometry.length; index++) {
      final contour = fallbackContourGeometry[index];
      final hull = _convexHull(contour.points);
      hullDiagnostics.add({
        'contour_index': index,
        'contour_area': contour.area,
        'contour_point_count': contour.points.length,
        'hull_point_count': hull.length,
        'contour_points': _pointsToJson(contour.points),
        'hull_points': _pointsToJson(hull),
      });
    }

    final lineFitting = result.fallbackLineFittingQuadrilateralDebug?.toJson();
    final lineFitMap = lineFitting is Map<String, dynamic>
        ? lineFitting
        : <String, dynamic>{};
    final expectedHullCount = lineFitMap['hull_point_count'];
    Map<String, Object?>? selectedHullDiagnostic;
    List<Point<int>>? selectedHull;

    // Prefer the hull used by the line-fitting result. If no exact match is
    // available, use the largest fallback hull and record that fact.
    for (final diagnostic in hullDiagnostics) {
      if (diagnostic['hull_point_count'] == expectedHullCount) {
        selectedHullDiagnostic = diagnostic;
        final contourIndex = diagnostic['contour_index']! as int;
        selectedHull = _convexHull(fallbackContourGeometry[contourIndex].points);
        break;
      }
    }
    selectedHull ??= hullDiagnostics.isEmpty
        ? null
        : _convexHull(
            fallbackContourGeometry[
              hullDiagnostics.indexOf(
                hullDiagnostics.reduce(
                  (a, b) => (a['hull_point_count']! as int) >=
                          (b['hull_point_count']! as int)
                      ? a
                      : b,
                ),
              )
            ].points,
          );
    selectedHullDiagnostic ??= hullDiagnostics.isEmpty
        ? null
        : hullDiagnostics.reduce(
            (a, b) => (a['hull_point_count']! as int) >=
                    (b['hull_point_count']! as int)
                ? a
                : b,
          );

    final hullSimplification = selectedHull == null
        ? <Map<String, Object?>>[]
        : _simplificationDiagnostics(selectedHull);

    final linePointDiagnostics = selectedHull == null
        ? <String, Object?>{
            'available': false,
            'reason': 'No fallback contour hull available.',
          }
        : _linePointDiagnostics(
            selectedHull,
            lineFitMap['lines'],
          );

    final report = <String, Object?>{
      'document_id': id,
      'document_type': document['document_type'],
      'degradation_profile': document['degradation_profile'],
      'rotation_deg': transform?['rotation_deg'],
      'source_image': document['image'],
      'source_width': oriented.width,
      'source_height': oriented.height,
      'detection_width': result.width,
      'detection_height': result.height,
      'bright_region_closing_kernel_size': brightKernel,
      'detection_path': result.detectionPath,
      'detected': result.corners != null,
      'detected_corners': result.corners?.points
          .map((point) => [point.x, point.y])
          .toList(),
      'edge_contour_count': result.edgeContourCount,
      'edge_contours': result.edgeContours.map((c) => c.toJson()).toList(),
      'fallback_threshold': result.fallbackThreshold,
      'fallback_contour_count': result.fallbackContourCount,
      'fallback_contours': fallbackContours.map((c) => c.toJson()).toList(),
      'edge_quadrilateral_debug':
          result.edgeQuadrilateralDebug?.toJson(),
      'fallback_quadrilateral_debug':
          result.fallbackQuadrilateralDebug?.toJson(),
      'fallback_convex_hull_quadrilateral':
          result.fallbackConvexHullQuadrilateralDebug?.toJson(),
      'fallback_line_fitting_quadrilateral': lineFitting,
      'geometry_detail': {
        'convex_hulls_by_fallback_contour': hullDiagnostics,
        'selected_line_fit_hull': selectedHullDiagnostic,
        'selected_hull_simplification_samples': hullSimplification,
        'selected_hull_point_line_residuals': linePointDiagnostics,
        'notes': [
          'Nearest-line assignment is a diagnostic projection, not the exact ',
              'arc partition selected internally by the line-fitting search.',
          'Simplification samples use the same simplifyClosedContour ',
              'implementation and hull bounding-box diagonal.',
        ],
      },
      'stages': result.stages.keys.toList(),
    };

    await File(
      '${docOut.path}${Platform.pathSeparator}diagnostics.json',
    ).writeAsString(
      const JsonEncoder.withIndent('  ').convert(report),
    );

    stdout.writeln(
      '$id: detected=${result.corners != null}, '
      'path=${result.detectionPath}, '
      'edgeContours=${result.edgeContourCount}, '
      'fallbackContours=${result.fallbackContourCount}, '
      'lineFit=${lineFitMap['detected']}',
    );
    processed++;
  }

  stdout.writeln(
    'Processed $processed document(s). Output: ${output.path}',
  );
}

List<Map<String, Object?>> _simplificationDiagnostics(
  List<Point<int>> hull,
) {
  if (hull.length < 3) return const [];
  final minX = hull.map((point) => point.x).reduce(min);
  final maxX = hull.map((point) => point.x).reduce(max);
  final minY = hull.map((point) => point.y).reduce(min);
  final maxY = hull.map((point) => point.y).reduce(max);
  final diagonal = sqrt(
    (maxX - minX) * (maxX - minX) +
        (maxY - minY) * (maxY - minY),
  );

  final factors = <double>[
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.06,
    0.07,
    for (var i = 71; i <= 200; i++) i / 1000,
  ];

  return factors.map((factor) {
    final epsilon = diagonal * factor;
    final simplified = simplifyClosedContour(hull, epsilon);
    return <String, Object?>{
      'simplification_factor': factor,
      'epsilon': epsilon,
      'point_count': simplified.length,
      'points': _pointsToJson(simplified),
    };
  }).toList();
}

Map<String, Object?> _linePointDiagnostics(
  List<Point<int>> hull,
  Object? rawLines,
) {
  if (rawLines is! List || rawLines.length != 4) {
    return {
      'available': false,
      'reason': 'Line fitting did not return four fitted lines.',
    };
  }

  final lines = rawLines
      .whereType<Map>()
      .map((line) => {
            'a': (line['a'] as num).toDouble(),
            'b': (line['b'] as num).toDouble(),
            'c': (line['c'] as num).toDouble(),
            'rms': (line['rms'] as num?)?.toDouble(),
          })
      .toList();

  if (lines.length != 4) {
    return {
      'available': false,
      'reason': 'Could not parse four fitted lines.',
    };
  }

  final perLine = List.generate(4, (_) => <double>[]);
  final points = <Map<String, Object?>>[];

  for (var index = 0; index < hull.length; index++) {
    final point = hull[index];
    final distances = lines.map((line) {
      return (line['a']! * point.x +
              line['b']! * point.y +
              line['c']!)
          .abs();
    }).toList();

    var nearest = 0;
    for (var i = 1; i < distances.length; i++) {
      if (distances[i] < distances[nearest]) nearest = i;
    }
    perLine[nearest].add(distances[nearest]);

    points.add({
      'hull_index': index,
      'x': point.x,
      'y': point.y,
      'nearest_fitted_line': nearest,
      'distance_to_nearest_line_px': distances[nearest],
      'distance_to_each_line_px': distances,
    });
  }

  final lineSummaries = List.generate(4, (index) {
    final values = perLine[index];
    final mean = values.isEmpty
        ? null
        : values.reduce((a, b) => a + b) / values.length;
    final maxDistance = values.isEmpty ? null : values.reduce(max);
    return {
      'line_index': index,
      'nearest_point_count': values.length,
      'mean_nearest_residual_px': mean,
      'max_nearest_residual_px': maxDistance,
      'nearest_residuals_px': values,
    };
  });

  return {
    'available': true,
    'assignment_method': 'nearest_fitted_line',
    'point_count': hull.length,
    'points': points,
    'line_summaries': lineSummaries,
  };
}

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

List<Map<String, int>> _pointsToJson(List<Point<int>> points) {
  return points
      .map((point) => {'x': point.x, 'y': point.y})
      .toList();
}

Uint8List _toGrayscale(img.Image image) {
  final pixels = Uint8List(image.width * image.height);
  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      pixels[y * image.width + x] =
          (pixel.r * 77 + pixel.g * 150 + pixel.b * 29) ~/ 256;
    }
  }
  return pixels;
}

Map<String, String> _parseArgs(List<String> args) {
  final result = <String, String>{
    'dataset': 'ml/ocr/dataset/real_world_synthetic_v2',
    'split': 'validation',
    'ids': 'laboratory_0009,medication_0028',
    'bright-kernel': '5',
  };

  for (var i = 0; i < args.length; i++) {
    final argument = args[i];
    if (argument == '--help' || argument == '-h') {
      stdout.writeln(
        'Usage: dart run tool/document_scanner_debug.dart '
        '[--dataset PATH] [--split train|validation|test] '
        '[--ids id1,id2] [--output PATH] [--bright-kernel ODD_INTEGER]',
      );
      exit(0);
    }
    if (!argument.startsWith('--') || i + 1 >= args.length) {
      throw ArgumentError('Invalid argument: $argument');
    }

    final key = argument.substring(2);
    if (!{
      'dataset',
      'split',
      'ids',
      'output',
      'bright-kernel',
    }.contains(key)) {
      throw ArgumentError('Unknown option: $argument');
    }
    result[key] = args[++i];
  }

  if (!{'train', 'validation', 'test'}.contains(result['split'])) {
    throw ArgumentError.value(result['split'], 'split');
  }

  final kernel = int.tryParse(result['bright-kernel']!);
  if (kernel == null || kernel < 1 || kernel.isEven) {
    throw ArgumentError.value(
      result['bright-kernel'],
      'bright-kernel',
      'Must be a positive odd integer.',
    );
  }
  return result;
}

import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/document_scanner_core.dart';
import 'package:nursery/core/document_scanner/processing/contour_detector.dart';
import 'package:nursery/core/document_scanner/processing/edge_detection.dart';
import 'package:nursery/models/contour.dart';
import 'package:nursery/models/document_corners.dart';

/// Diagnostic-only experiment:
/// refine each side of the existing line-fit quadrilateral by searching for
/// locally strong Sobel gradients along the side normal, then refit the side.
/// This does not change production scanner behaviour.
Future<void> main(List<String> args) async {
  final options = _parseArgs(args);
  final dataset = Directory(options['dataset']!);
  final manifest = File(
    '${dataset.path}${Platform.pathSeparator}documents_${options['split']}.jsonl',
  );
  if (!await manifest.exists()) {
    stderr.writeln('Manifest not found: ${manifest.path}');
    exitCode = 2;
    return;
  }

  final geometryById = await _loadGeometryManifest(options['geometry-manifest']!);
  final ids = options['ids']!
      .split(',')
      .map((v) => v.trim())
      .where((v) => v.isNotEmpty)
      .toSet();
  final output = Directory(options['output']!);
  await output.create(recursive: true);
  final report = <Map<String, Object?>>[];
  const scanner = DocumentScannerCore();

  for (final line in await manifest.readAsLines()) {
    if (line.trim().isEmpty) continue;
    final record = jsonDecode(line) as Map<String, dynamic>;
    final id = record['document_id'] as String;
    if (ids.isNotEmpty && !ids.contains('all') && !ids.contains(id)) continue;

    final relative = (record['image'] as String).replaceAll(
      '/', Platform.pathSeparator,
    );
    final file = File(
      '${dataset.path}${Platform.pathSeparator}$relative',
    );
    if (!await file.exists()) {
      stderr.writeln('Missing image: ${file.path}');
      continue;
    }
    final decoded = img.decodeImage(await file.readAsBytes());
    if (decoded == null) {
      stderr.writeln('Could not decode $id');
      continue;
    }
    final oriented = img.bakeOrientation(decoded);
    const maxDimension = 1000;
    final scale = min(
      1.0,
      maxDimension / max(oriented.width, oriented.height),
    );
    final image = scale < 1
        ? img.copyResize(
            oriented,
            width: max(1, (oriented.width * scale).round()),
            height: max(1, (oriented.height * scale).round()),
          )
        : oriented;
    final gray = _grayscale(image);
    final debug = scanner.detectWithDebug(
      gray,
      image.width,
      image.height,
      brightRegionClosingKernelSize: 5,
    );
    final initial = debug.fallbackLineFittingQuadrilateralDebug?.corners;
    final docDir = Directory(
      '${output.path}${Platform.pathSeparator}$id',
    );
    await docDir.create(recursive: true);

    if (initial == null) {
      report.add({
        'document_id': id,
        'status': 'no_initial_line_fit',
        'line_fit': debug.fallbackLineFittingQuadrilateralDebug?.toJson(),
      });
      stdout.writeln('$id: no initial line-fit quadrilateral');
      continue;
    }

    final gradients = detectGradients(gray, image.width, image.height);
    final brightMask = debug.stages['bright_region_closing'];
    final contours = brightMask == null
        ? <Contour>[]
        : findContours(brightMask, image.width, image.height, minArea: 100);
    final localRefinement = _refineContourGuided(
      initial,
      contours,
      gradients.magnitude,
      image.width,
      image.height,
    );

    final refined = _selectGlobalQuadrilateral(
      initial,
      localRefinement,
      image.width,
      image.height,
    );

    // V7 uses the selected bright-region contour for candidate line fitting.
    final contourAudit = contours.isEmpty
        ? <String, Object?>{'available': false, 'reason': 'no_contours'}
        : _auditContourSupport(contours, initial);

    final heat = img.Image(width: image.width, height: image.height);
    var maxMagnitude = 1;
    for (final value in gradients.magnitude) {
      if (value > maxMagnitude) maxMagnitude = value;
    }
    for (var y = 0; y < image.height; y++) {
      for (var x = 0; x < image.width; x++) {
        final value = gradients.magnitude[y * image.width + x];
        final normalized = (value * 255 / maxMagnitude).round().clamp(0, 255);
        heat.setPixelRgb(x, y, normalized, normalized, normalized);
      }
    }
    await File(
      '${docDir.path}${Platform.pathSeparator}sobel_magnitude.png',
    ).writeAsBytes(img.encodePng(heat));

    final initialJson = _cornersJson(initial);
    final geometry = geometryById[id];
    final gtRaw = geometry?['visible_ground_truth_polygon'] as List<dynamic>?;
    final gtPolygon = gtRaw?.map((point) {
      final pair = point as List<dynamic>;
      return Point<double>(
        (pair[0] as num).toDouble() * image.width / 1274.0,
        (pair[1] as num).toDouble() * image.height / 1799.0,
      );
    }).toList();
    final initialIoU = gtPolygon == null ? null : _polygonIoU(
      initial.points, gtPolygon,
    );
    final refinedPoints = (refined['corners'] as List<dynamic>?)?.map((p) {
      final point = p as Map<String, dynamic>;
      return Point<double>((point['x'] as num).toDouble(), (point['y'] as num).toDouble());
    }).toList();
    final refinedIoU = (gtPolygon == null || refinedPoints == null)
        ? null : _polygonIoU(refinedPoints, gtPolygon);
    final initialToRefinedCornerDisplacements = refinedPoints == null
        ? null
        : List.generate(4, (i) {
            final a = initial.points[i];
            final b = refinedPoints[i];
            return sqrt(pow(a.x - b.x, 2) + pow(a.y - b.y, 2));
          });
    report.add({
      'document_id': id,
      'image_width': image.width,
      'image_height': image.height,
      'status': refined['status'],
      'initial_line_fit': debug.fallbackLineFittingQuadrilateralDebug?.toJson(),
      'initial_corners': initialJson,
      'ground_truth_available': gtPolygon != null,
      'initial_ground_truth_iou': initialIoU,
      'refined_ground_truth_iou': refinedIoU,
      'ground_truth_iou_delta': (initialIoU == null || refinedIoU == null)
          ? null : refinedIoU - initialIoU,
      'corner_displacement_px': initialToRefinedCornerDisplacements,
      'refinement': refined,
      'contour_guided_audit': contourAudit,
    });
    stdout.writeln(
      '$id: ${refined['status']}, '
      'valid=${refined['valid']}, '
      'points=${refined['total_selected_points']}, '
      'refinedSides=${refined['refined_side_count']}, '
      'fallbackSides=${refined['fallback_side_count']}',
    );
  }

  final reportFile = File(
    '${output.path}${Platform.pathSeparator}gradient_refinement_report.json',
  );
  await reportFile.writeAsString(
    const JsonEncoder.withIndent('  ').convert({
      'method':
          'V7: robust contour-guided side fitting with global quadrilateral selection; ground truth used only for evaluation',
      'search_radius_px': int.parse(options['radius']!),
      'samples_per_side': int.parse(options['samples']!),
      'results': report,
    }),
  );
  stdout.writeln('Report: ${reportFile.path}');
}


Map<String, Object?> _auditContourSupport(
  List<Contour> contours,
  DocumentCorners initial,
) {
  if (contours.isEmpty) {
    return {'available': true, 'contour_count': 0, 'selected_contour_area': 0};
  }
  final selected = contours.reduce((a, b) => a.area >= b.area ? a : b);
  final points = selected.points
      .map((p) => Point<double>(p.x.toDouble(), p.y.toDouble()))
      .toList();
  final corners = initial.points;
  final sideReports = <Map<String, Object?>>[];
  for (var side = 0; side < 4; side++) {
    final a = corners[side];
    final b = corners[(side + 1) % 4];
    final dx = b.x - a.x;
    final dy = b.y - a.y;
    final lengthSquared = dx * dx + dy * dy;
    final length = sqrt(lengthSquared);
    final support = <Point<double>>[];
    final projected = <double>[];
    for (final p in points) {
      final t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / lengthSquared;
      if (t < -0.03 || t > 1.03) continue;
      final distance = ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / length;
      if (distance <= 18.0) {
        support.add(p);
        projected.add(t.clamp(0.0, 1.0));
      }
    }
    projected.sort();
    var coverage = 0.0;
    if (projected.length >= 2) {
      coverage = (projected.last - projected.first).clamp(0.0, 1.0);
    }
    final fit = _robustFit(support);
    sideReports.add({
      'side_index': side,
      'support_point_count': support.length,
      'support_ratio_of_contour': support.length / points.length,
      'longitudinal_coverage': coverage,
      'fit_available': fit != null,
      'contour_fit_rms_px': fit?.rms,
      'contour_fit_median_residual_px': fit?.medianResidual,
      'contour_fit_inlier_ratio_3px': fit?.inlierRatio,
      'interpretation':
          support.length < 8 ? 'insufficient_contour_support' :
          coverage < 0.55 ? 'fragmented_or_partial_support' : 'support_available',
    });
  }
  return {
    'available': true,
    'contour_count': contours.length,
    'selected_contour_area': selected.area,
    'selected_contour_point_count': points.length,
    'side_reports': sideReports,
    'note': 'Contour support is diagnostic only and does not affect the selected quadrilateral.',
  };
}


/// Fits each side from points belonging to the largest closed bright-region
/// contour. Points are assigned to a side only when they lie in a narrow
/// corridor around its initial segment. Robust fitting trims outliers; a
/// candidate must pass support, coverage, residual, and baseline checks.
Map<String, Object?> _refineContourGuided(
  DocumentCorners initial,
  List<Contour> contours,
  Uint16List magnitude,
  int width,
  int height,
) {
  final corners = initial.points;
  final fittedLines = <_Line>[];
  final reports = <Map<String, Object?>>[];
  var refinedCount = 0;
  var totalPoints = 0;

  if (contours.isEmpty) {
    return {
      'status': 'no_contours',
      'valid': false,
      'side_reports': reports,
    };
  }

  final selectedContour = contours.reduce(
    (a, b) => a.area >= b.area ? a : b,
  );
  final contourPoints = selectedContour.points
      .map((p) => Point<double>(p.x.toDouble(), p.y.toDouble()))
      .toList();

  for (var side = 0; side < 4; side++) {
    final start = corners[side];
    final end = corners[(side + 1) % 4];
    final dx = end.x - start.x;
    final dy = end.y - start.y;
    final lengthSquared = dx * dx + dy * dy;
    final length = sqrt(lengthSquared);
    final baselineLine = _lineThrough(start, end);
    final support = <Point<double>>[];
    final projected = <double>[];

    for (final point in contourPoints) {
      final t = ((point.x - start.x) * dx +
              (point.y - start.y) * dy) /
          lengthSquared;
      if (t < -0.02 || t > 1.02) continue;
      final distance =
          ((point.x - start.x) * dy - (point.y - start.y) * dx).abs() /
              length;
      if (distance <= 18.0) {
        support.add(point);
        projected.add(t.clamp(0.0, 1.0));
      }
    }

    projected.sort();
    final coverage = projected.length < 2
        ? 0.0
        : (projected.last - projected.first).clamp(0.0, 1.0);
    final robust = _robustFit(support);
    final baseline = _measureLine(baselineLine, support);
    final meanGradient = support.isEmpty
        ? 0.0
        : support
                .map((p) {
                  final x = p.x.round().clamp(0, width - 1);
                  final y = p.y.round().clamp(0, height - 1);
                  return magnitude[y * width + x].toDouble();
                })
                .fold<double>(0.0, (sum, value) => sum + value) /
            support.length;

    const minSupportPoints = 30;
    const minCoverage = 0.55;
    const maxRms = 8.0;
    const maxMedianResidual = 4.0;
    const minInlierRatio = 0.50;
    const maxRegression = 0.50;
    final reasons = <String>[];
    if (support.length < minSupportPoints) {
      reasons.add('insufficient_support_points');
    }
    if (coverage < minCoverage) reasons.add('insufficient_longitudinal_coverage');
    if (robust == null) {
      reasons.add('robust_fit_unavailable');
    } else {
      if (robust.rms > maxRms) reasons.add('contour_rms_above_maximum');
      if (robust.medianResidual > maxMedianResidual) {
        reasons.add('contour_median_residual_above_maximum');
      }
      if (robust.inlierRatio < minInlierRatio) {
        reasons.add('contour_inlier_ratio_below_minimum');
      }
      if (baseline == null || robust.rms > baseline.rms + maxRegression) {
        reasons.add('no_improvement_over_initial_side');
      }
    }

    final accepted = reasons.isEmpty;
    final chosenLine = accepted ? robust!.line : baselineLine;
    if (accepted) refinedCount++;
    totalPoints += support.length;
    fittedLines.add(chosenLine);
    reports.add({
      'side_index': side,
      'support_point_count': support.length,
      'longitudinal_coverage': coverage,
      'mean_sobel_magnitude_at_contour': meanGradient,
      'baseline_rms_px': baseline?.rms,
      'robust_fit_available': robust != null,
      'robust_rms_px': robust?.rms,
      'robust_median_residual_px': robust?.medianResidual,
      'robust_inlier_ratio_3px': robust?.inlierRatio,
      'confidence_accepted': accepted,
      'rejection_reasons': reasons,
      'decision': accepted ? 'refined' : 'fallback_to_initial_side',
      'line': {
        'a': chosenLine.a,
        'b': chosenLine.b,
        'c': chosenLine.c,
      },
      'selected_points': support.map((p) => [p.x, p.y]).toList(),
    });
  }

  final refinedCorners = <Point<double>>[];
  for (var i = 0; i < 4; i++) {
    final point = _intersection(
      fittedLines[(i + 3) % 4],
      fittedLines[i],
    );
    if (point == null) {
      return {
        'status': 'rejected_parallel_adjacent_lines',
        'valid': false,
        'side_reports': reports,
      };
    }
    refinedCorners.add(point);
  }
  final validation = _validateQuad(refinedCorners, width, height);
  return {
    'status': validation ?? 'candidate',
    'valid': validation == null,
    'corners': refinedCorners
        .map((p) => {'x': p.x, 'y': p.y})
        .toList(),
    'refined_side_count': refinedCount,
    'fallback_side_count': 4 - refinedCount,
    'total_selected_points': totalPoints,
    'side_reports': reports,
  };
}

/// Selects the four document sides as one coupled quadrilateral.
///
/// V4 makes a local decision per side. V5 evaluates every combination of
/// baseline and locally accepted refined lines (at most 2^4 = 16), then
/// chooses the valid quadrilateral with the lowest joint objective.
Map<String, Object?> _selectGlobalQuadrilateral(
  DocumentCorners initial,
  Map<String, Object?> local,
  int width,
  int height,
) {
  final rawReports = local['side_reports'];
  if (rawReports is! List || rawReports.length != 4 ||
      local['valid'] != true) {
    return {
      ...local,
      'global_selection': {
        'status': 'not_run_local_refinement_invalid',
      },
    };
  }

  final initialCorners = initial.points;
  final baselineLines = List<_Line>.generate(4, (i) =>
      _lineThrough(initialCorners[i], initialCorners[(i + 1) % 4]));

  final candidateLines = <_Line?>[];
  final candidateRms = <double?>[];
  final baselineRms = <double?>[];
  for (var i = 0; i < 4; i++) {
    final report = rawReports[i] as Map<String, dynamic>;
    baselineRms.add((report['baseline_rms_px'] as num?)?.toDouble());
    candidateRms.add((report['robust_rms_px'] as num?)?.toDouble());
    final lineRaw = report['line'] as Map<String, dynamic>?;
    final isRefined = report['decision'] == 'refined';
    if (isRefined && lineRaw != null) {
      candidateLines.add(_Line(
        (lineRaw['a'] as num).toDouble(),
        (lineRaw['b'] as num).toDouble(),
        (lineRaw['c'] as num).toDouble(),
      ));
    } else {
      candidateLines.add(null);
    }
  }

  var bestScore = double.infinity;
  List<Point<double>>? bestCorners;
  var bestMask = 0;
  var validCombinationCount = 0;
  final combinationReports = <Map<String, Object?>>[];

  for (var mask = 0; mask < 16; mask++) {
    final selectedLines = <_Line>[];
    var localFitCost = 0.0;
    var selectedRefinements = 0;
    var usable = true;

    for (var side = 0; side < 4; side++) {
      final useCandidate = (mask & (1 << side)) != 0;
      if (useCandidate && candidateLines[side] == null) {
        usable = false;
        break;
      }
      selectedLines.add(useCandidate
          ? candidateLines[side]!
          : baselineLines[side]);
      final rms = useCandidate ? candidateRms[side] : baselineRms[side];
      if (rms == null || !rms.isFinite) {
        usable = false;
        break;
      }
      localFitCost += rms;
      if (useCandidate) selectedRefinements++;
    }
    if (!usable) continue;

    final corners = <Point<double>>[];
    for (var i = 0; i < 4; i++) {
      final point = _intersection(
        selectedLines[(i + 3) % 4],
        selectedLines[i],
      );
      if (point == null) {
        usable = false;
        break;
      }
      corners.add(point);
    }
    if (!usable) continue;

    final validation = _validateQuad(corners, width, height);
    if (validation != null) {
      combinationReports.add({
        'mask': mask,
        'valid': false,
        'rejection_reason': validation,
      });
      continue;
    }

    validCombinationCount++;
    var displacement = 0.0;
    for (var i = 0; i < 4; i++) {
      displacement += sqrt(
        pow(corners[i].x - initialCorners[i].x, 2) +
        pow(corners[i].y - initialCorners[i].y, 2),
      );
    }

    // Joint objective: fit residual plus a modest penalty for moving the
    // original corners. This prevents tiny local RMS gains from causing
    // disproportionate global corner movement.
    final displacementPenalty = 0.05 * displacement;
    final score = localFitCost + displacementPenalty;
    combinationReports.add({
      'mask': mask,
      'valid': true,
      'selected_refinement_count': selectedRefinements,
      'local_fit_cost_px': localFitCost,
      'corner_displacement_sum_px': displacement,
      'displacement_penalty': displacementPenalty,
      'joint_score': score,
    });

    if (score < bestScore) {
      bestScore = score;
      bestCorners = corners;
      bestMask = mask;
    }
  }

  if (bestCorners == null) {
    return {
      ...local,
      'status': 'rejected_no_valid_global_combination',
      'valid': false,
      'global_selection': {
        'status': 'no_valid_combination',
        'valid_combination_count': validCombinationCount,
        'combinations': combinationReports,
      },
    };
  }

  final selectedCount = List.generate(4, (i) =>
      (bestMask & (1 << i)) != 0).where((v) => v).length;
  final cornerDisplacements = List.generate(4, (i) {
    final dx = bestCorners![i].x - initialCorners[i].x;
    final dy = bestCorners[i].y - initialCorners[i].y;
    return sqrt(dx * dx + dy * dy);
  });
  final maxCornerDisplacement = cornerDisplacements.reduce(
    (a, b) => a > b ? a : b,
  );
  final totalCornerDisplacement = cornerDisplacements.fold<double>(
    0.0,
    (sum, value) => sum + value,
  );

  // Conservative no-op guard: sub-pixel changes below this threshold are
  // treated as numerical noise and the original geometry is retained.
  const minimumMeaningfulCornerDisplacementPx = 0.10;
  final isNoOp = maxCornerDisplacement <
      minimumMeaningfulCornerDisplacementPx;

  return {
    ...local,
    'status': isNoOp ? 'unchanged_below_displacement_threshold' : 'candidate',
    'valid': true,
    'corners': (isNoOp ? initialCorners : bestCorners)
        .map((p) => {'x': p.x, 'y': p.y}).toList(),
    'refined_side_count': isNoOp ? 0 : selectedCount,
    'fallback_side_count': isNoOp ? 4 : 4 - selectedCount,
    'global_selection': {
      'status': isNoOp ? 'no_op_fallback' : 'selected',
      'selected_mask': isNoOp ? 0 : bestMask,
      'selected_sides': isNoOp
          ? <int>[]
          : List.generate(4, (i) =>
              (bestMask & (1 << i)) != 0 ? i : null)
              .whereType<int>().toList(),
      'valid_combination_count': validCombinationCount,
      'joint_score': bestScore,
      'max_corner_displacement_px': maxCornerDisplacement,
      'total_corner_displacement_px': totalCornerDisplacement,
      'minimum_meaningful_corner_displacement_px':
          minimumMeaningfulCornerDisplacementPx,
      'objective': 'sum_of_selected_side_rms_plus_0.05_times_total_corner_displacement_px',
      'combinations': combinationReports,
    },
  };
}

_Line _lineThrough(Point<double> start, Point<double> end) {
  final dx = end.x - start.x;
  final dy = end.y - start.y;
  final length = sqrt(dx * dx + dy * dy);
  final a = -dy / length;
  final b = dx / length;
  return _Line(a, b, -(a * start.x + b * start.y));
}

class _Line {
  const _Line(this.a, this.b, this.c);
  final double a;
  final double b;
  final double c;
}

class _Fit {
  const _Fit(this.line, this.rms, this.medianResidual, this.inlierRatio);
  final _Line line;
  final double rms;
  final double medianResidual;
  final double inlierRatio;
}

_Fit? _robustFit(List<Point<double>> points) {
  if (points.length < 8) return null;
  var active = List<Point<double>>.from(points);
  _Line? line;

  // Iteratively trim large residuals to reduce interference from text and
  // unrelated edges. The threshold is bounded to avoid overfitting.
  for (var iteration = 0; iteration < 3; iteration++) {
    line = _tls(active);
    if (line == null) return null;
    final residuals = points
        .map((p) => (line!.a * p.x + line.b * p.y + line.c).abs())
        .toList()
      ..sort();
    final median = residuals[residuals.length ~/ 2];
    final cutoff = max(3.0, min(10.0, median * 2.5));
    active = points
        .where(
          (p) => (line!.a * p.x + line.b * p.y + line.c).abs() <= cutoff,
        )
        .toList();
    if (active.length < 8) return null;
  }

  line = _tls(active);
  if (line == null) return null;
  final residuals = points
      .map((p) => (line!.a * p.x + line.b * p.y + line.c).abs())
      .toList()
    ..sort();
  final rms = sqrt(
    residuals.fold<double>(0, (sum, value) => sum + value * value) /
        residuals.length,
  );
  final median = residuals[residuals.length ~/ 2];
  final inliers = residuals.where((value) => value <= 3).length;
  return _Fit(line, rms, median, inliers / residuals.length);
}

_Fit? _measureLine(_Line line, List<Point<double>> points) {
  if (points.isEmpty) return null;
  final residuals = points
      .map((p) => (line.a * p.x + line.b * p.y + line.c).abs())
      .toList()
    ..sort();
  final rms = sqrt(
    residuals.fold<double>(0, (sum, value) => sum + value * value) /
        residuals.length,
  );
  return _Fit(
    line,
    rms,
    residuals[residuals.length ~/ 2],
    residuals.where((value) => value <= 3).length / residuals.length,
  );
}

Future<Map<String, Map<String, dynamic>>> _loadGeometryManifest(String path) async {
  final file = File(path);
  if (!await file.exists()) return {};
  final result = <String, Map<String, dynamic>>{};
  for (final line in await file.readAsLines()) {
    if (line.trim().isEmpty) continue;
    final row = jsonDecode(line) as Map<String, dynamic>;
    final id = row['document_id'];
    if (id is String) result[id] = row;
  }
  return result;
}

double _polygonIoU(List<Point<double>> a, List<Point<double>> b) {
  final intersection = _clipPolygon(List<Point<double>>.from(a), b);
  final areaA = _polygonArea(a);
  final areaB = _polygonArea(b);
  final areaI = intersection.length < 3 ? 0.0 : _polygonArea(intersection);
  final union = areaA + areaB - areaI;
  return union <= 0 ? 0.0 : areaI / union;
}

List<Point<double>> _clipPolygon(
  List<Point<double>> subject,
  List<Point<double>> clip,
) {
  var output = subject;
  final orientation = _signedArea(clip) >= 0 ? 1.0 : -1.0;
  for (var i = 0; i < clip.length; i++) {
    final c1 = clip[i];
    final c2 = clip[(i + 1) % clip.length];
    final input = output;
    output = [];
    if (input.isEmpty) break;
    var previous = input.last;
    for (final current in input) {
      final currentInside = _inside(current, c1, c2, orientation);
      final previousInside = _inside(previous, c1, c2, orientation);
      if (currentInside) {
        if (!previousInside) {
          final cross = _segmentIntersection(previous, current, c1, c2);
          if (cross != null) output.add(cross);
        }
        output.add(current);
      } else if (previousInside) {
        final cross = _segmentIntersection(previous, current, c1, c2);
        if (cross != null) output.add(cross);
      }
      previous = current;
    }
  }
  return output;
}

bool _inside(Point<double> p, Point<double> a, Point<double> b, double orientation) =>
    orientation * ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)) >= -1e-8;

Point<double>? _segmentIntersection(
  Point<double> p1, Point<double> p2, Point<double> q1, Point<double> q2,
) {
  final rx = p2.x - p1.x;
  final ry = p2.y - p1.y;
  final sx = q2.x - q1.x;
  final sy = q2.y - q1.y;
  final denominator = rx * sy - ry * sx;
  if (denominator.abs() < 1e-10) return null;
  final qpx = q1.x - p1.x;
  final qpy = q1.y - p1.y;
  final t = (qpx * sy - qpy * sx) / denominator;
  return Point<double>(p1.x + t * rx, p1.y + t * ry);
}

double _signedArea(List<Point<double>> points) {
  var sum = 0.0;
  for (var i = 0; i < points.length; i++) {
    final a = points[i];
    final b = points[(i + 1) % points.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum / 2;
}

_Line? _tls(List<Point<double>> points) {
  if (points.length < 2) return null;
  final mx = points.fold<double>(0, (s, p) => s + p.x) / points.length;
  final my = points.fold<double>(0, (s, p) => s + p.y) / points.length;
  var xx = 0.0;
  var yy = 0.0;
  var xy = 0.0;
  for (final p in points) {
    final dx = p.x - mx;
    final dy = p.y - my;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  final theta = 0.5 * atan2(2 * xy, xx - yy);
  final a = -sin(theta);
  final b = cos(theta);
  return _Line(a, b, -(a * mx + b * my));
}

Point<double>? _intersection(_Line a, _Line b) {
  final determinant = a.a * b.b - b.a * a.b;
  if (determinant.abs() < 1e-6) return null;
  return Point<double>(
    (a.b * b.c - b.b * a.c) / determinant,
    (a.c * b.a - b.c * a.a) / determinant,
  );
}

String? _validateQuad(List<Point<double>> p, int width, int height) {
  if (p.length != 4) return 'rejected_corner_count';
  var sign = 0;
  for (var i = 0; i < 4; i++) {
    final a = p[i];
    final b = p[(i + 1) % 4];
    final c = p[(i + 2) % 4];
    if (a.x < -width * 0.05 || a.x > width * 1.05 ||
        a.y < -height * 0.05 || a.y > height * 1.05) {
      return 'rejected_corner_outside_image';
    }
    final cross = (b.x - a.x) * (c.y - b.y) -
        (b.y - a.y) * (c.x - b.x);
    if (cross.abs() < 1e-3) return 'rejected_degenerate_corner';
    final current = cross > 0 ? 1 : -1;
    if (sign != 0 && current != sign) return 'rejected_non_convex';
    sign = current;
    final sideLength = sqrt(pow(b.x - a.x, 2) + pow(b.y - a.y, 2));
    if (sideLength < min(width, height) * 0.05) {
      return 'rejected_short_side';
    }
  }
  final area = _polygonArea(p);
  final imageArea = width.toDouble() * height.toDouble();

  // A document may legitimately occupy almost the entire camera frame.
  // Keep the minimum-area guard, but do not reject valid full-frame pages
  // merely because they exceed an arbitrary 98% threshold.
  if (area < imageArea * 0.05) return 'rejected_small_area';
  if (area > imageArea * 1.001) return 'rejected_excessive_area';
  return null;
}

double _polygonArea(List<Point<double>> points) {
  var sum = 0.0;
  for (var i = 0; i < points.length; i++) {
    final a = points[i];
    final b = points[(i + 1) % points.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum.abs() / 2;
}

Map<String, Object?> _cornersJson(DocumentCorners corners) => {
  'top_left': {'x': corners.topLeft.x, 'y': corners.topLeft.y},
  'top_right': {'x': corners.topRight.x, 'y': corners.topRight.y},
  'bottom_right': {'x': corners.bottomRight.x, 'y': corners.bottomRight.y},
  'bottom_left': {'x': corners.bottomLeft.x, 'y': corners.bottomLeft.y},
};

Uint8List _grayscale(img.Image image) {
  final pixels = Uint8List(image.width * image.height);
  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final p = image.getPixel(x, y);
      pixels[y * image.width + x] =
          (p.r * 77 + p.g * 150 + p.b * 29) ~/ 256;
    }
  }
  return pixels;
}

Map<String, String> _parseArgs(List<String> args) {
  final values = <String, String>{
    'dataset': 'ml/ocr/dataset/real_world_synthetic_v2',
    'split': 'validation',
    'ids': 'laboratory_0009,medication_0028',
    'output': 'ml/ocr/dataset/real_world_synthetic_v2/scanner_gradient_refinement',
    'radius': '35',
    'samples': '160',
    'geometry-manifest': 'ml/ocr/dataset/real_world_synthetic_v2/scanner_geometry_audit/geometry_validation.jsonl',
  };
  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg == '--help' || arg == '-h') {
      stdout.writeln(
        'Usage: dart run tool/document_scanner_gradient_refinement_v6.dart '
        '[--dataset PATH] [--split train|validation|test] [--ids id1,id2] '
        '[--output PATH] [--radius PX] [--samples N] [--geometry-manifest PATH]',
      );
      exit(0);
    }
    if (!arg.startsWith('--') || i + 1 >= args.length) {
      throw ArgumentError('Invalid argument: $arg');
    }
    final key = arg.substring(2);
    if (!values.containsKey(key)) throw ArgumentError('Unknown option: $arg');
    values[key] = args[++i];
  }
  if (!{'train', 'validation', 'test'}.contains(values['split'])) {
    throw ArgumentError.value(values['split'], 'split');
  }
  for (final key in ['radius', 'samples']) {
    final value = int.tryParse(values[key]!);
    if (value == null || value < 1) {
      throw ArgumentError.value(values[key], key);
    }
  }
  return values;
}

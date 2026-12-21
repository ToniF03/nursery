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
    final localRefinement = _refine(
      initial,
      gradients.gx,
      gradients.gy,
      gradients.magnitude,
      image.width,
      image.height,
      searchRadius: int.parse(options['radius']!),
      samplesPerSide: int.parse(options['samples']!),
    );

    final refined = _selectGlobalQuadrilateral(
      initial,
      localRefinement,
      image.width,
      image.height,
    );

    // V6 diagnostic: independently inspect support from the actual closed
    // bright-region contour. This is intentionally not fed into selection yet.
    final closedBright = debug.stages['bright_region_closing'];
    final contourAudit = closedBright == null
        ? <String, Object?>{'available': false, 'reason': 'bright_region_stage_missing'}
        : _auditContourSupport(
            findContours(
              closedBright,
              image.width,
              image.height,
              minArea: 100,
            ),
            initial,
          );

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
          'V6: V5 global selection plus independent closed-contour support audit (audit does not influence selection)',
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

Map<String, Object?> _refine(
  DocumentCorners initial,
  Int16List gx,
  Int16List gy,
  Uint16List magnitude,
  int width,
  int height, {
  required int searchRadius,
  required int samplesPerSide,
}) {
  final corners = initial.points;
  final fitted = <_Line>[];
  final sideReports = <Map<String, Object?>>[];
  var totalSelected = 0;
  var refinedSideCount = 0;

  for (var side = 0; side < 4; side++) {
    final start = corners[side];
    final end = corners[(side + 1) % 4];
    final dx = end.x - start.x;
    final dy = end.y - start.y;
    final length = sqrt(dx * dx + dy * dy);
    if (length < 20) {
      return {
        'status': 'rejected_short_initial_side',
        'valid': false,
        'side_reports': sideReports,
      };
    }

    final nx = -dy / length;
    final ny = dx / length;
    final offsets = List.generate(
      samplesPerSide,
      (sample) {
        final t = (sample + 0.5) / samplesPerSide;
        final baseX = start.x + t * dx;
        final baseY = start.y + t * dy;
        final scores = <double>[];
        final points = <Point<double>>[];
        final strengths = <double>[];

        for (var offset = -searchRadius; offset <= searchRadius; offset++) {
          final x = (baseX + nx * offset).round();
          final y = (baseY + ny * offset).round();
          if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
            scores.add(0);
            points.add(Point<double>(baseX, baseY));
            strengths.add(0);
            continue;
          }
          final index = y * width + x;
          final projected = (gx[index] * nx + gy[index] * ny).abs();
          scores.add(projected);
          points.add(Point<double>(x.toDouble(), y.toDouble()));
          strengths.add(magnitude[index].toDouble());
        }
        return _SampleCandidates(scores, points, strengths);
      },
    );

    // Dynamic programming chooses a continuous path through the side-normal
    // search corridor. Large jumps between adjacent samples are penalized.
    final path = _continuousPath(offsets, searchRadius);
    final selected = <Point<double>>[];
    final projectedStrengths = <double>[];
    final totalMagnitudes = <double>[];
    for (var i = 0; i < path.length; i++) {
      final candidate = offsets[i];
      final candidateIndex = path[i];
      selected.add(candidate.points[candidateIndex]);
      projectedStrengths.add(candidate.scores[candidateIndex]);
      totalMagnitudes.add(candidate.magnitudes[candidateIndex]);
    }

    final sortedStrengths = List<double>.from(projectedStrengths)..sort();
    final medianStrength = sortedStrengths[sortedStrengths.length ~/ 2];
    final strongRatio =
        projectedStrengths.where((value) => value >= 55).length /
        projectedStrengths.length;
    final robust = _robustFit(selected);

    // V4: gradient strength is diagnostic only. Geometry quality and a
    // comparison against the original side determine whether refinement wins.
    const maximumRobustRmsPx = 8.0;
    const maximumMedianResidualPx = 4.0;
    const minimumInlierRatio3Px = 0.50;
    const maximumSideDisplacementPx = 20.0;
    const maximumRmsRegressionPx = 0.50;

    final baseline = _measureLine(_lineThrough(start, end), selected);
    final midpoint = Point<double>((start.x + end.x) / 2, (start.y + end.y) / 2);
    final sideDisplacement = robust == null
        ? null
        : (robust.line.a * midpoint.x + robust.line.b * midpoint.y + robust.line.c).abs();
    final rejectionReasons = <String>[];
    if (robust == null) {
      rejectionReasons.add('robust_fit_unavailable');
    } else {
      if (robust.rms > maximumRobustRmsPx) {
        rejectionReasons.add('robust_rms_above_maximum');
      }
      if (robust.medianResidual > maximumMedianResidualPx) {
        rejectionReasons.add('median_residual_above_maximum');
      }
      if (robust.inlierRatio < minimumInlierRatio3Px) {
        rejectionReasons.add('inlier_ratio_below_minimum');
      }
      if (sideDisplacement! > maximumSideDisplacementPx) {
        rejectionReasons.add('side_displacement_above_maximum');
      }
      if (baseline == null || robust.rms > baseline.rms + maximumRmsRegressionPx) {
        rejectionReasons.add('no_improvement_over_initial_line');
      }
    }

    final confidenceAccepted = rejectionReasons.isEmpty;
    final _Line chosenLine;
    final String decision;
    if (confidenceAccepted) {
      chosenLine = robust!.line;
      decision = 'refined';
      refinedSideCount++;
    } else {
      chosenLine = _lineThrough(start, end);
      decision = 'fallback_to_initial_side';
    }
    fitted.add(chosenLine);
    totalSelected += selected.length;

    sideReports.add({
      'side_index': side,
      'sample_count': samplesPerSide,
      'selected_point_count': selected.length,
      'median_normal_gradient': medianStrength,
      'strong_gradient_ratio_55': strongRatio,
      'mean_gradient_magnitude': totalMagnitudes.isEmpty
          ? null
          : totalMagnitudes.reduce((a, b) => a + b) / totalMagnitudes.length,
      'baseline_rms_px': baseline?.rms,
      'rms_improvement_px': (baseline == null || robust == null)
          ? null : baseline.rms - robust.rms,
      'side_displacement_px': sideDisplacement,
      'robust_fit_available': robust != null,
      'robust_rms_px': robust?.rms,
      'robust_median_residual_px': robust?.medianResidual,
      'robust_inlier_ratio_3px': robust?.inlierRatio,
      'confidence_accepted': confidenceAccepted,
      'rejection_reasons': rejectionReasons,
      'decision': decision,
      'line': {
        'a': chosenLine.a,
        'b': chosenLine.b,
        'c': chosenLine.c,
      },
      'selected_points': selected.map((p) => [p.x, p.y]).toList(),
      'projected_gradient_strengths': projectedStrengths,
    });
  }

  final refinedCorners = <Point<double>>[];
  for (var i = 0; i < 4; i++) {
    final point = _intersection(fitted[(i + 3) % 4], fitted[i]);
    if (point == null) {
      return {
        'status': 'rejected_parallel_adjacent_lines',
        'valid': false,
        'side_reports': sideReports,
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
    'refined_side_count': refinedSideCount,
    'fallback_side_count': 4 - refinedSideCount,
    'total_selected_points': totalSelected,
    'side_reports': sideReports,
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
  return {
    ...local,
    'status': 'candidate',
    'valid': true,
    'corners': bestCorners.map((p) => {'x': p.x, 'y': p.y}).toList(),
    'refined_side_count': selectedCount,
    'fallback_side_count': 4 - selectedCount,
    'global_selection': {
      'status': 'selected',
      'selected_mask': bestMask,
      'selected_sides': List.generate(4, (i) =>
          (bestMask & (1 << i)) != 0 ? i : null)
          .whereType<int>().toList(),
      'valid_combination_count': validCombinationCount,
      'joint_score': bestScore,
      'objective': 'sum_of_selected_side_rms_plus_0.05_times_total_corner_displacement_px',
      'combinations': combinationReports,
    },
  };
}

class _SampleCandidates {
  const _SampleCandidates(this.scores, this.points, this.magnitudes);
  final List<double> scores;
  final List<Point<double>> points;
  final List<double> magnitudes;
}

List<int> _continuousPath(
  List<_SampleCandidates> samples,
  int searchRadius,
) {
  final stateCount = searchRadius * 2 + 1;
  final costs = List<double>.generate(
    stateCount,
    (state) => -samples.first.scores[state] / 50 +
        0.025 * (state - searchRadius).abs(),
  );
  final backPointers = <List<int>>[];

  for (var sample = 1; sample < samples.length; sample++) {
    final nextCosts = List<double>.filled(stateCount, double.infinity);
    final previous = List<int>.filled(stateCount, 0);
    for (var current = 0; current < stateCount; current++) {
      for (var prior = 0; prior < stateCount; prior++) {
        final jump = (current - prior).abs();
        final transitionPenalty = 0.11 * jump;
        final candidate = costs[prior] +
            transitionPenalty -
            samples[sample].scores[current] / 50 +
            0.025 * (current - searchRadius).abs();
        if (candidate < nextCosts[current]) {
          nextCosts[current] = candidate;
          previous[current] = prior;
        }
      }
    }
    backPointers.add(previous);
    for (var i = 0; i < stateCount; i++) {
      costs[i] = nextCosts[i];
    }
  }

  var state = 0;
  for (var i = 1; i < stateCount; i++) {
    if (costs[i] < costs[state]) state = i;
  }
  final path = List<int>.filled(samples.length, 0);
  path[path.length - 1] = state;
  for (var sample = samples.length - 1; sample > 0; sample--) {
    state = backPointers[sample - 1][state];
    path[sample - 1] = state;
  }
  return path;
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
  if (area < width * height * 0.05) return 'rejected_small_area';
  if (area > width * height * 0.98) return 'rejected_excessive_area';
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

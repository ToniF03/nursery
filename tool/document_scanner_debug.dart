import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/document_scanner_core.dart';

Future<void> main(List<String> args) async {
  final options = _parseArgs(args);
  final dataset = Directory(options['dataset']!);
  final split = options['split']!;
  final ids = options['ids']!
      .split(',')
      .map((e) => e.trim())
      .where((e) => e.isNotEmpty)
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
        '${dataset.path}${Platform.pathSeparator}scanner_debug',
  );
  await output.create(recursive: true);
  final documents = await manifest.readAsLines();
  const scanner = DocumentScannerCore();

  var processed = 0;
  for (final line in documents) {
    if (line.trim().isEmpty) continue;
    final doc = jsonDecode(line) as Map<String, dynamic>;
    final id = doc['document_id'] as String;
    if (!ids.contains(id)) continue;

    final relative = (doc['image'] as String).replaceAll(
      '/',
      Platform.pathSeparator,
    );
    final imageFile = File('${dataset.path}${Platform.pathSeparator}$relative');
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
    final scale = min(1.0, maxDimension / max(oriented.width, oriented.height));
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
      brightRegionClosingKernelSize: int.parse(options['bright-kernel']!),
    );

    final transform = doc['transform'] as Map<String, dynamic>?;

    final docOut = Directory('${output.path}${Platform.pathSeparator}$id');
    await docOut.create(recursive: true);

    for (final entry in result.stages.entries) {
      final stageImage = img.Image(width: result.width, height: result.height);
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

    final report = {
      'document_id': id,
      'document_type': doc['document_type'],
      'degradation_profile': doc['degradation_profile'],
      'rotation_deg': transform?['rotation_deg'],
      'source_image': doc['image'],
      'source_width': oriented.width,
      'source_height': oriented.height,
      'detection_width': result.width,
      'detection_height': result.height,
      'bright_region_closing_kernel_size': int.parse(options['bright-kernel']!),
      'detection_path': result.detectionPath,
      'detected': result.corners != null,
      'detected_corners': result.corners?.points
          .map((p) => [p.x, p.y])
          .toList(),
      'edge_contour_count': result.edgeContourCount,
      'edge_contours': result.edgeContours.map((c) => c.toJson()).toList(),
      'fallback_threshold': result.fallbackThreshold,
      'fallback_contour_count': result.fallbackContourCount,
      'fallback_contours': result.fallbackContours
          .map((c) => c.toJson())
          .toList(),
      'edge_quadrilateral_debug': result.edgeQuadrilateralDebug?.toJson(),
      'fallback_quadrilateral_debug': result.fallbackQuadrilateralDebug
          ?.toJson(),
      'fallback_convex_hull_quadrilateral': result
          .fallbackConvexHullQuadrilateralDebug
          ?.toJson(),
      'fallback_line_fitting_quadrilateral': result
          .fallbackLineFittingQuadrilateralDebug
          ?.toJson(),
      'stages': result.stages.keys.toList(),
    };
    await File(
      '${docOut.path}${Platform.pathSeparator}diagnostics.json',
    ).writeAsString(const JsonEncoder.withIndent('  ').convert(report));
    stdout.writeln(
      '$id: detected=${result.corners != null}, path=${result.detectionPath}, '
      'edgeContours=${result.edgeContourCount}, fallbackContours=${result.fallbackContourCount}',
    );
    processed++;
  }

  stdout.writeln('Processed $processed document(s). Output: ${output.path}');
}

Uint8List _toGrayscale(img.Image image) {
  final pixels = Uint8List(image.width * image.height);
  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final p = image.getPixel(x, y);
      pixels[y * image.width + x] = (p.r * 77 + p.g * 150 + p.b * 29) ~/ 256;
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
    final arg = args[i];
    if (arg == '--help' || arg == '-h') {
      stdout.writeln(
        'Usage: dart run tool/document_scanner_debug.dart '
        '[--dataset PATH] [--split validation] [--ids id1,id2] '
        '[--output PATH] [--bright-kernel ODD_INTEGER]',
      );
      exit(0);
    }
    if (!arg.startsWith('--') || i + 1 >= args.length) {
      throw ArgumentError('Invalid argument: $arg');
    }
    final key = arg.substring(2);
    if (!{'dataset', 'split', 'ids', 'output', 'bright-kernel'}.contains(key)) {
      throw ArgumentError('Unknown option: $arg');
    }
    result[key] = args[++i];
  }
  if (!{'train', 'validation', 'test'}.contains(result['split'])) {
    throw ArgumentError.value(result['split'], 'split');
  }
  final brightKernel = int.tryParse(result['bright-kernel']!);
  if (brightKernel == null || brightKernel < 1 || brightKernel.isEven) {
    throw ArgumentError.value(
      result['bright-kernel'],
      'bright-kernel',
      'Must be a positive odd integer.',
    );
  }
  return result;
}

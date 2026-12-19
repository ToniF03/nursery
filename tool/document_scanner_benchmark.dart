import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/document_scanner_core.dart';
import 'package:nursery/models/document_corners.dart';

/// Runs Nursery's existing document detector against a synthetic document
/// benchmark split and exports the detected corners as JSONL.
///
/// Usage:
///   dart run tool/document_scanner_benchmark.dart \
///     --dataset ml/ocr/dataset/real_world_synthetic_v2 \
///     --split test
///
/// The benchmark images are already page-sized, flat document images.
/// Therefore the page boundary is assumed to be the image boundary:
/// (0,0), (width-1,0), (width-1,height-1), (0,height-1).
/// This is NOT a camera-photo perspective benchmark. It is a detector
/// compatibility/sanity benchmark on flat synthetic page images.
Future<void> main(List<String> args) async {
  final options = _parseArgs(args);
  final datasetDir = Directory(options['dataset']!);
  final split = options['split']!;
  final documentsFile = File(
    '${datasetDir.path}${Platform.pathSeparator}documents_$split.jsonl',
  );
  final outputDir = Directory(
    options['output'] ??
        '${datasetDir.path}${Platform.pathSeparator}scanner_results',
  );

  if (!await datasetDir.exists()) {
    stderr.writeln('Dataset directory does not exist: ${datasetDir.path}');
    exitCode = 2;
    return;
  }
  if (!await documentsFile.exists()) {
    stderr.writeln('Document manifest does not exist: ${documentsFile.path}');
    exitCode = 2;
    return;
  }

  await outputDir.create(recursive: true);
  final outputFile = File(
    '${outputDir.path}${Platform.pathSeparator}scanner_$split.jsonl',
  );
  final summaryFile = File(
    '${outputDir.path}${Platform.pathSeparator}scanner_${split}_summary.json',
  );

  final lines = await documentsFile.readAsLines();
  final output = outputFile.openWrite();
  var processed = 0;
  var detected = 0;
  var failed = 0;
  var totalMilliseconds = 0.0;
  final byType = <String, Map<String, int>>{};
  final byProfile = <String, Map<String, int>>{};

  try {
    for (var index = 0; index < lines.length; index++) {
      if (lines[index].trim().isEmpty) continue;

      final document = jsonDecode(lines[index]) as Map<String, dynamic>;
      final documentId = document['document_id'] as String;
      final imageRelativePath = document['image'] as String;
      final documentType = document['document_type'] as String? ?? 'unknown';
      final degradation =
          document['degradation_profile'] as String? ?? 'unknown';
      final expectedWidth = (document['width'] as num).toInt();
      final expectedHeight = (document['height'] as num).toInt();
      final imageFile = File(
        '${datasetDir.path}${Platform.pathSeparator}'
        '${imageRelativePath.replaceAll('/', Platform.pathSeparator)}',
      );

      final typeStats = byType.putIfAbsent(
        documentType,
        () => {'total': 0, 'detected': 0, 'failed': 0},
      );
      final profileStats = byProfile.putIfAbsent(
        degradation,
        () => {'total': 0, 'detected': 0, 'failed': 0},
      );
      typeStats['total'] = typeStats['total']! + 1;
      profileStats['total'] = profileStats['total']! + 1;

      final stopwatch = Stopwatch()..start();
      Map<String, dynamic> record;

      try {
        if (!await imageFile.exists()) {
          throw FileSystemException('Image not found', imageFile.path);
        }

        final bytes = await imageFile.readAsBytes();
        final decoded = img.decodeImage(bytes);
        if (decoded == null) {
          throw const FormatException('Image could not be decoded.');
        }
        final oriented = img.bakeOrientation(decoded);

        if (oriented.width != expectedWidth ||
            oriented.height != expectedHeight) {
          throw FormatException(
            'Image dimensions differ from manifest. '
            'Manifest=${expectedWidth}x$expectedHeight, '
            'actual=${oriented.width}x${oriented.height}.',
          );
        }

        // Match captured_image_processor.dart: detect at max 1000 px,
        // then scale the returned corners back to original image space.
        const maxDetectionDimension = 1000;
        final scale = min(
          1.0,
          maxDetectionDimension / max(oriented.width, oriented.height),
        );
        final detectionImage = scale < 1
            ? img.copyResize(
                oriented,
                width: max(1, (oriented.width * scale).round()),
                height: max(1, (oriented.height * scale).round()),
              )
            : oriented;

        final grayscale = _toGrayscale(detectionImage);
        const scanner = DocumentScannerCore();
        DocumentCorners? corners;

        if (documentId == 'medication_0028') {
          final debug = scanner.detectWithDebug(
            grayscale,
            detectionImage.width,
            detectionImage.height,
            brightRegionClosingKernelSize: 5,
          );

          final diagnostic = {
            'document_id': documentId,
            'detection_path': debug.detectionPath,
            'detected': debug.corners != null,

            'fallback_threshold': debug.fallbackThreshold,
            'fallback_contour_count': debug.fallbackContourCount,

            'fallback_contours': debug.fallbackContours
                .map((c) => c.toJson())
                .toList(),

            'edge_quadrilateral': debug.edgeQuadrilateralDebug?.toJson(),

            'fallback_quadrilateral': debug.fallbackQuadrilateralDebug
                ?.toJson(),
          };

          final diagnosticFile = File(
            'ml/ocr/dataset/real_world_synthetic_v2/'
            'scanner_results/medication_0028_debug.json',
          );

          await diagnosticFile.parent.create(recursive: true);

          await diagnosticFile.writeAsString(
            const JsonEncoder.withIndent('  ').convert(diagnostic),
          );

          stdout.writeln('Debug report written: ${diagnosticFile.path}');

          corners = debug.corners;
        } else {
          corners = scanner.detect(
            grayscale,
            detectionImage.width,
            detectionImage.height,
            brightRegionClosingKernelSize: 5,
          );
        }

        final scaledCorners = corners == null
            ? null
            : _scaleCorners(
                corners,
                oriented.width / detectionImage.width,
                oriented.height / detectionImage.height,
              );

        stopwatch.stop();
        totalMilliseconds += stopwatch.elapsedMicroseconds / 1000.0;
        processed++;

        if (scaledCorners != null) {
          detected++;
          typeStats['detected'] = typeStats['detected']! + 1;
          profileStats['detected'] = profileStats['detected']! + 1;
        } else {
          failed++;
          typeStats['failed'] = typeStats['failed']! + 1;
          profileStats['failed'] = profileStats['failed']! + 1;
        }

        record = {
          'document_id': documentId,
          'image': imageRelativePath,
          'document_type': documentType,
          'degradation_profile': degradation,
          'split': split,
          'image_width': oriented.width,
          'image_height': oriented.height,
          'ground_truth_corners': _pageBoundary(
            oriented.width,
            oriented.height,
          ),
          'detected': scaledCorners != null,
          'detected_corners': scaledCorners == null
              ? null
              : _cornersToJson(scaledCorners),
          'elapsed_ms': stopwatch.elapsedMicroseconds / 1000.0,
          'error': null,
        };
      } catch (error) {
        stopwatch.stop();
        failed++;
        processed++;
        typeStats['failed'] = typeStats['failed']! + 1;
        profileStats['failed'] = profileStats['failed']! + 1;
        totalMilliseconds += stopwatch.elapsedMicroseconds / 1000.0;

        record = {
          'document_id': documentId,
          'image': imageRelativePath,
          'document_type': documentType,
          'degradation_profile': degradation,
          'split': split,
          'detected': false,
          'detected_corners': null,
          'elapsed_ms': stopwatch.elapsedMicroseconds / 1000.0,
          'error': error.toString(),
        };
      }

      output.writeln(jsonEncode(record));
      stdout.writeln(
        '[$processed/${lines.length}] $documentId '
        'detected=${record['detected']} '
        'time=${(record['elapsed_ms'] as num).toStringAsFixed(1)} ms',
      );
    }
  } finally {
    await output.flush();
    await output.close();
  }

  final summary = {
    'benchmark': 'nursery_synthetic_document_scanner',
    'version': 1,
    'split': split,
    'documents_file': documentsFile.path,
    'results_file': outputFile.path,
    'documents_processed': processed,
    'documents_detected': detected,
    'documents_failed_or_not_detected': failed,
    'detection_rate': processed == 0 ? 0.0 : detected / processed,
    'mean_elapsed_ms': processed == 0 ? 0.0 : totalMilliseconds / processed,
    'by_document_type': byType,
    'by_degradation_profile': byProfile,
    'ground_truth_assumption':
        'Synthetic page occupies the full image; page corners are the image '
        'corners. No perspective distortion or camera background is present.',
    'limitations': [
      'This split measures detection behavior on flat page images.',
      'It does not measure perspective recovery from photographed pages.',
      'A null detection is counted as a failure.',
      'Corner error and IoU should only be interpreted if the page boundary ',
      'is a valid target for this detector.',
    ],
  };

  await summaryFile.writeAsString(
    const JsonEncoder.withIndent('  ').convert(summary),
  );

  stdout.writeln('\n${List.filled(68, '=').join()}');
  stdout.writeln('NURSERY DOCUMENT SCANNER BENCHMARK');
  stdout.writeln(List.filled(68, '=').join());
  stdout.writeln('Split:       $split');
  stdout.writeln('Processed:   $processed');
  stdout.writeln('Detected:    $detected');
  stdout.writeln('Not found:   $failed');
  stdout.writeln(
    'Detection:   ${(100 * (processed == 0 ? 0 : detected / processed)).toStringAsFixed(2)}%',
  );
  stdout.writeln(
    'Mean time:   ${(processed == 0 ? 0 : totalMilliseconds / processed).toStringAsFixed(2)} ms',
  );
  stdout.writeln('Results:     ${outputFile.path}');
  stdout.writeln('Summary:     ${summaryFile.path}');
}

Map<String, String> _parseArgs(List<String> args) {
  final result = <String, String>{
    'dataset': 'ml/ocr/dataset/real_world_synthetic_v2',
    'split': 'test',
  };

  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg == '--help' || arg == '-h') {
      stdout.writeln(
        'Usage: dart run tool/document_scanner_benchmark.dart '
        '[--dataset PATH] [--split train|validation|test] [--output PATH]',
      );
      exit(0);
    }
    if (!arg.startsWith('--') || i + 1 >= args.length) {
      throw ArgumentError('Invalid argument: $arg');
    }
    final key = arg.substring(2);
    if (!{'dataset', 'split', 'output'}.contains(key)) {
      throw ArgumentError('Unknown option: $arg');
    }
    result[key] = args[++i];
  }

  if (!{'train', 'validation', 'test'}.contains(result['split'])) {
    throw ArgumentError.value(
      result['split'],
      'split',
      'Must be train, validation, or test.',
    );
  }
  return result;
}

Uint8List _toGrayscale(img.Image image) {
  final grayscale = Uint8List(image.width * image.height);
  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      grayscale[y * image.width + x] =
          (pixel.r * 77 + pixel.g * 150 + pixel.b * 29) ~/ 256;
    }
  }
  return grayscale;
}

DocumentCorners _scaleCorners(
  DocumentCorners corners,
  double scaleX,
  double scaleY,
) {
  Point<double> scale(Point<double> point) =>
      Point(point.x * scaleX, point.y * scaleY);
  return DocumentCorners(
    topLeft: scale(corners.topLeft),
    topRight: scale(corners.topRight),
    bottomRight: scale(corners.bottomRight),
    bottomLeft: scale(corners.bottomLeft),
  );
}

List<List<double>> _cornersToJson(DocumentCorners corners) => [
  [corners.topLeft.x, corners.topLeft.y],
  [corners.topRight.x, corners.topRight.y],
  [corners.bottomRight.x, corners.bottomRight.y],
  [corners.bottomLeft.x, corners.bottomLeft.y],
];

List<List<double>> _pageBoundary(int width, int height) => [
  [0, 0],
  [width - 1, 0],
  [width - 1, height - 1],
  [0, height - 1],
];

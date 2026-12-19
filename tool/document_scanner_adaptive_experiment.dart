import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/processing/contour_detector.dart';
import 'package:nursery/core/document_scanner/processing/edge_detection.dart';

/// Isolated adaptive-threshold experiment. Does not call or modify production
/// document detection. Writes masks and component metrics for visual review.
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

  final ids = options['ids']!
      .split(',')
      .map((value) => value.trim())
      .where((value) => value.isNotEmpty)
      .toSet();
  final output = Directory(options['output']!);
  await output.create(recursive: true);

  const windows = [31, 51, 71, 101];
  const offsets = [5, 10, 15];
  const closingKernel = 5;

  final report = <Map<String, Object?>>[];
  for (final line in await manifest.readAsLines()) {
    if (line.trim().isEmpty) continue;
    final document = jsonDecode(line) as Map<String, dynamic>;
    final id = document['document_id'] as String;
    if (!ids.contains(id)) continue;

    final relative = (document['image'] as String).replaceAll(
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
    final resized = scale < 1
        ? img.copyResize(
            oriented,
            width: max(1, (oriented.width * scale).round()),
            height: max(1, (oriented.height * scale).round()),
          )
        : oriented;
    final gray = _toGrayscale(resized);
    final folder = Directory('${output.path}${Platform.pathSeparator}$id');
    await folder.create(recursive: true);

    final globalThreshold = _otsuThreshold(gray);
    final globalMask = Uint8List.fromList(
      gray.map((value) => value > globalThreshold ? 255 : 0).toList(),
    );
    final globalClosed = morphologicalClosing(
      globalMask,
      resized.width,
      resized.height,
      kernelSize: closingKernel,
    );
    await _writeMask(
      globalClosed,
      resized.width,
      resized.height,
      File('${folder.path}${Platform.pathSeparator}global_otsu.png'),
    );
    report.add(
      _summarize(
        id,
        'global_otsu',
        globalThreshold,
        globalClosed,
        resized.width,
        resized.height,
      ),
    );

    for (final window in windows) {
      for (final offset in offsets) {
        final mask = _adaptiveMeanThreshold(
          gray,
          resized.width,
          resized.height,
          windowSize: window,
          offset: offset,
        );
        final closed = morphologicalClosing(
          mask,
          resized.width,
          resized.height,
          kernelSize: closingKernel,
        );
        final name = 'adaptive_w${window}_c$offset';
        await _writeMask(
          closed,
          resized.width,
          resized.height,
          File('${folder.path}${Platform.pathSeparator}$name.png'),
        );
        report.add(
          _summarize(id, name, null, closed, resized.width, resized.height),
        );
      }
    }
    stdout.writeln('Processed $id (${resized.width}x${resized.height})');
  }

  final reportFile = File(
    '${output.path}${Platform.pathSeparator}adaptive_threshold_report.json',
  );
  await reportFile.writeAsString(
    const JsonEncoder.withIndent('  ').convert({
      'method':
          'Integral-image local mean threshold: pixel > localMean - offset',
      'window_sizes': windows,
      'offsets': offsets,
      'closing_kernel_size': closingKernel,
      'results': report,
    }),
  );
  stdout.writeln('Report: ${reportFile.path}');
}

Uint8List _adaptiveMeanThreshold(
  Uint8List pixels,
  int width,
  int height, {
  required int windowSize,
  required int offset,
}) {
  if (windowSize < 3 || windowSize.isEven) {
    throw ArgumentError.value(windowSize, 'windowSize');
  }
  final stride = width + 1;
  final integral = Int64List((width + 1) * (height + 1));
  for (var y = 1; y <= height; y++) {
    var rowSum = 0;
    for (var x = 1; x <= width; x++) {
      rowSum += pixels[(y - 1) * width + (x - 1)];
      integral[y * stride + x] = integral[(y - 1) * stride + x] + rowSum;
    }
  }

  final radius = windowSize ~/ 2;
  final result = Uint8List(pixels.length);
  for (var y = 0; y < height; y++) {
    final y0 = max(0, y - radius);
    final y1 = min(height, y + radius + 1);
    for (var x = 0; x < width; x++) {
      final x0 = max(0, x - radius);
      final x1 = min(width, x + radius + 1);
      final sum =
          integral[y1 * stride + x1] -
          integral[y0 * stride + x1] -
          integral[y1 * stride + x0] +
          integral[y0 * stride + x0];
      final area = (x1 - x0) * (y1 - y0);
      final localMean = sum / area;
      result[y * width + x] = pixels[y * width + x] > localMean - offset
          ? 255
          : 0;
    }
  }
  return result;
}

int _otsuThreshold(Uint8List pixels) {
  final histogram = Int64List(256);
  var totalBrightness = 0.0;
  for (final value in pixels) {
    histogram[value]++;
    totalBrightness += value;
  }
  final total = pixels.length;
  var backgroundWeight = 0;
  var backgroundBrightness = 0.0;
  var bestVariance = -1.0;
  var threshold = 127;
  for (var value = 0; value < 256; value++) {
    backgroundWeight += histogram[value];
    if (backgroundWeight == 0) continue;
    final foregroundWeight = total - backgroundWeight;
    if (foregroundWeight == 0) break;
    backgroundBrightness += value * histogram[value];
    final backgroundMean = backgroundBrightness / backgroundWeight;
    final foregroundMean =
        (totalBrightness - backgroundBrightness) / foregroundWeight;
    final difference = backgroundMean - foregroundMean;
    final variance =
        backgroundWeight * foregroundWeight * difference * difference;
    if (variance > bestVariance) {
      bestVariance = variance;
      threshold = value;
    }
  }
  return threshold;
}

Map<String, Object?> _summarize(
  String id,
  String variant,
  int? threshold,
  Uint8List mask,
  int width,
  int height,
) {
  final contours = findContours(mask, width, height, minArea: 100)
    ..sort((a, b) => b.area.compareTo(a.area));
  final largest = contours.isEmpty ? null : contours.first;
  return {
    'document_id': id,
    'variant': variant,
    'otsu_threshold': ?threshold,
    'foreground_pixels': mask.where((value) => value > 0).length,
    'foreground_ratio': mask.where((value) => value > 0).length / mask.length,
    'contour_count': contours.length,
    'largest_component': largest == null
        ? null
        : {
            'area_pixels': largest.area,
            'bbox': [largest.minX, largest.minY, largest.maxX, largest.maxY],
            'bbox_fill_ratio': largest.area / (largest.width * largest.height),
          },
  };
}

Future<void> _writeMask(
  Uint8List pixels,
  int width,
  int height,
  File file,
) async {
  final image = img.Image(width: width, height: height);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final value = pixels[y * width + x];
      image.setPixelRgb(x, y, value, value, value);
    }
  }
  await file.writeAsBytes(img.encodePng(image));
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
    'output': 'ml/ocr/dataset/real_world_synthetic_v2/scanner_adaptive_experiment',
  };
  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg == '--help' || arg == '-h') {
      stdout.writeln(
        'Usage: dart run tool/document_scanner_adaptive_experiment.dart '
        '[--dataset PATH] [--split train|validation|test] '
        '[--ids id1,id2] [--output PATH]',
      );
      exit(0);
    }
    if (!arg.startsWith('--') || i + 1 >= args.length) {
      throw ArgumentError('Invalid argument: $arg');
    }
    final key = arg.substring(2);
    if (!result.containsKey(key)) {
      throw ArgumentError('Unknown option: $arg');
    }
    result[key] = args[++i];
  }
  if (!{'train', 'validation', 'test'}.contains(result['split'])) {
    throw ArgumentError.value(result['split'], 'split');
  }
  return result;
}

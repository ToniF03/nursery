import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:nursery/core/document_scanner/processing/gaussian_blur.dart';
import 'package:nursery/core/document_scanner/processing/image_helper.dart';

void main() {
  tearDown(() {
    debugDefaultTargetPlatformOverride = null;
  });

  test('copies YUV luminance while respecting row padding', () {
    debugDefaultTargetPlatformOverride = TargetPlatform.android;
    final frame = _frame(
      format: 35,
      width: 2,
      height: 2,
      bytes: [10, 20, 99, 30, 40],
      bytesPerRow: 3,
      bytesPerPixel: 1,
    );

    expect(cameraImageToGrayscalePixels(frame), [10, 20, 30, 40]);
  });

  test('copies NV21 luminance while respecting pixel stride', () {
    debugDefaultTargetPlatformOverride = TargetPlatform.android;
    final frame = _frame(
      format: 17,
      width: 2,
      height: 1,
      bytes: [10, 99, 20],
      bytesPerRow: 3,
      bytesPerPixel: 2,
    );

    expect(cameraImageToGrayscalePixels(frame), [10, 20]);
  });

  test('samples directly into a smaller grayscale buffer', () {
    debugDefaultTargetPlatformOverride = TargetPlatform.android;
    final frame = _frame(
      format: 35,
      width: 4,
      height: 4,
      bytes: List.generate(16, (index) => index * 10),
      bytesPerRow: 4,
      bytesPerPixel: 1,
    );

    final sampled = cameraImageToGrayscaleFrame(frame, maxDimension: 2);

    expect((sampled.width, sampled.height), (2, 2));
    expect(sampled.pixels, [0, 20, 80, 100]);
    expect((sampled.sourceWidth, sampled.sourceHeight), (4, 4));
  });

  test('converts BGRA pixels to grayscale', () {
    debugDefaultTargetPlatformOverride = TargetPlatform.iOS;
    final frame = _frame(
      format: 1111970369,
      width: 2,
      height: 1,
      bytes: [0, 0, 255, 255, 255, 0, 0, 255],
      bytesPerRow: 8,
      bytesPerPixel: 4,
    );

    expect(cameraImageToGrayscalePixels(frame), [76, 28]);
  });

  test('rejects unsupported image formats', () {
    debugDefaultTargetPlatformOverride = TargetPlatform.android;
    final frame = _frame(
      format: 256,
      width: 1,
      height: 1,
      bytes: [0],
      bytesPerRow: 1,
      bytesPerPixel: 1,
    );

    expect(() => cameraImageToGrayscalePixels(frame), throwsUnsupportedError);
  });

  test('blur preserves a constant image and validates dimensions', () {
    final pixels = Uint8List.fromList(List.filled(9, 127));

    expect(applyGaussianBlur(pixels, 3, 3), List.filled(9, 127));
    expect(() => applyGaussianBlur(pixels, 2, 2), throwsArgumentError);
  });

  test('saves grayscale PNG data at the requested path', () async {
    final directory = await Directory.systemTemp.createTemp('nursery_scan_');
    addTearDown(() => directory.delete(recursive: true));
    final path =
        '${directory.path}${Platform.pathSeparator}nested${Platform.pathSeparator}scan.png';

    await saveGrayscaleImage(Uint8List.fromList([0, 255]), 2, 1, path);

    final decoded = img.decodePng(await File(path).readAsBytes());
    expect(decoded, isNotNull);
    expect(decoded!.getPixel(0, 0).r, 0);
    expect(decoded.getPixel(1, 0).r, 255);
  });
}

CameraImage _frame({
  required int format,
  required int width,
  required int height,
  required List<int> bytes,
  required int bytesPerRow,
  required int bytesPerPixel,
}) {
  // ignore: deprecated_member_use
  return CameraImage.fromPlatformData({
    'format': format,
    'width': width,
    'height': height,
    'planes': [
      {
        'bytes': Uint8List.fromList(bytes),
        'bytesPerRow': bytesPerRow,
        'bytesPerPixel': bytesPerPixel,
      },
    ],
  });
}

import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;

/// Converts a camera frame into tightly packed, row-major grayscale pixels.
Uint8List cameraImageToGrayscalePixels(CameraImage frame) {
  return cameraImageToGrayscaleFrame(
    frame,
    maxDimension: max(frame.width, frame.height),
  ).pixels;
}

class CameraGrayscaleFrame {
  const CameraGrayscaleFrame({
    required this.pixels,
    required this.width,
    required this.height,
    required this.sourceWidth,
    required this.sourceHeight,
  });

  final Uint8List pixels;
  final int width;
  final int height;
  final int sourceWidth;
  final int sourceHeight;
}

/// Converts a frame while sampling directly into a smaller analysis buffer.
CameraGrayscaleFrame cameraImageToGrayscaleFrame(
  CameraImage frame, {
  required int maxDimension,
}) {
  _validateDimensions(frame.width, frame.height);
  if (maxDimension <= 0) {
    throw ArgumentError.value(maxDimension, 'maxDimension');
  }
  if (frame.planes.isEmpty) {
    throw const FormatException('Camera frame has no image planes.');
  }

  final scale = min(1.0, maxDimension / max(frame.width, frame.height));
  final width = max(1, (frame.width * scale).round());
  final height = max(1, (frame.height * scale).round());
  final plane = frame.planes.first;
  final grayscale = Uint8List(width * height);

  switch (frame.format.group) {
    case ImageFormatGroup.yuv420:
    case ImageFormatGroup.nv21:
      _copyLuminancePlane(frame, plane, grayscale, width, height);
    case ImageFormatGroup.bgra8888:
      _convertBgraPlane(frame, plane, grayscale, width, height);
    default:
      throw UnsupportedError(
        'Unsupported camera image format: ${frame.format.group}.',
      );
  }

  return CameraGrayscaleFrame(
    pixels: grayscale,
    width: width,
    height: height,
    sourceWidth: frame.width,
    sourceHeight: frame.height,
  );
}

void _copyLuminancePlane(
  CameraImage frame,
  Plane plane,
  Uint8List output,
  int outputWidth,
  int outputHeight,
) {
  final pixelStride = plane.bytesPerPixel ?? 1;
  _validatePlane(
    plane,
    frame.width,
    frame.height,
    pixelStride,
    bytesPerPixel: 1,
  );

  for (var y = 0; y < outputHeight; y++) {
    final sourceY = y * frame.height ~/ outputHeight;
    final rowOffset = sourceY * plane.bytesPerRow;
    final outputRowOffset = y * outputWidth;
    for (var x = 0; x < outputWidth; x++) {
      final sourceX = x * frame.width ~/ outputWidth;
      output[outputRowOffset + x] =
          plane.bytes[rowOffset + sourceX * pixelStride];
    }
  }
}

void _convertBgraPlane(
  CameraImage frame,
  Plane plane,
  Uint8List output,
  int outputWidth,
  int outputHeight,
) {
  final pixelStride = plane.bytesPerPixel ?? 4;
  _validatePlane(
    plane,
    frame.width,
    frame.height,
    pixelStride,
    bytesPerPixel: 4,
  );

  for (var y = 0; y < outputHeight; y++) {
    final sourceY = y * frame.height ~/ outputHeight;
    final rowOffset = sourceY * plane.bytesPerRow;
    final outputRowOffset = y * outputWidth;
    for (var x = 0; x < outputWidth; x++) {
      final sourceX = x * frame.width ~/ outputWidth;
      final pixelOffset = rowOffset + sourceX * pixelStride;
      final blue = plane.bytes[pixelOffset];
      final green = plane.bytes[pixelOffset + 1];
      final red = plane.bytes[pixelOffset + 2];
      output[outputRowOffset + x] = (red * 77 + green * 150 + blue * 29) >> 8;
    }
  }
}

void _validatePlane(
  Plane plane,
  int width,
  int height,
  int pixelStride, {
  required int bytesPerPixel,
}) {
  final minimumRowBytes = (width - 1) * pixelStride + bytesPerPixel;
  final minimumLength = (height - 1) * plane.bytesPerRow + minimumRowBytes;
  if (pixelStride < bytesPerPixel ||
      plane.bytesPerRow < minimumRowBytes ||
      plane.bytes.length < minimumLength) {
    throw const FormatException(
      'Camera image plane data is smaller than expected.',
    );
  }
}

Uint8List grayscalePixelsToPng(Uint8List pixels, int width, int height) {
  validatePixelBuffer(pixels, width, height);
  final image = img.Image(width: width, height: height, numChannels: 1);

  for (var y = 0; y < height; y++) {
    final rowOffset = y * width;
    for (var x = 0; x < width; x++) {
      final value = pixels[rowOffset + x];
      image.setPixelRgb(x, y, value, value, value);
    }
  }

  return Uint8List.fromList(img.encodePng(image));
}

Future<void> saveGrayscaleImage(
  Uint8List pixels,
  int width,
  int height,
  String path,
) async {
  if (path.trim().isEmpty) {
    throw ArgumentError.value(path, 'path', 'Must not be empty.');
  }

  final file = File(path);
  await file.parent.create(recursive: true);
  await file.writeAsBytes(grayscalePixelsToPng(pixels, width, height));
}

void _validateDimensions(int width, int height) {
  if (width <= 0 || height <= 0) {
    throw ArgumentError('Image dimensions must be positive.');
  }
}

void validatePixelBuffer(Uint8List pixels, int width, int height) {
  _validateDimensions(width, height);
  if (pixels.length != width * height) {
    throw ArgumentError('Image dimensions do not match the pixel data.');
  }
}

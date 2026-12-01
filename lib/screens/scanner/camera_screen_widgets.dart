import 'dart:math';
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/models/document_corners.dart';

class CapturedPhotoView extends StatelessWidget {
  const CapturedPhotoView({
    required this.photoBytes,
    required this.mirrored,
    required this.rotationQuarterTurns,
    required this.onFlip,
    required this.onRotateClockwise,
    required this.onRotateCounterClockwise,
    required this.onRetake,
    required this.onUse,
    super.key,
  });

  final Future<Uint8List>? photoBytes;
  final bool mirrored;
  final int rotationQuarterTurns;
  final VoidCallback onFlip;
  final VoidCallback onRotateClockwise;
  final VoidCallback onRotateCounterClockwise;
  final VoidCallback onRetake;
  final VoidCallback onUse;

  @override
  Widget build(BuildContext context) {
    final localizations = AppLocalizations.of(context)!;
    return Column(
      children: [
        Wrap(
          children: [
            IconButton(
              icon: const Icon(Icons.flip_outlined),
              onPressed: photoBytes == null ? null : onFlip,
              tooltip: localizations.flipPhoto,
            ),
            IconButton(
              icon: const Icon(Icons.rotate_90_degrees_ccw_outlined),
              onPressed: photoBytes == null ? null : onRotateCounterClockwise,
              tooltip: localizations.rotatePhotoCounterClockwise,
            ),
            IconButton(
              icon: const Icon(Icons.rotate_90_degrees_cw_outlined),
              onPressed: photoBytes == null ? null : onRotateClockwise,
              tooltip: localizations.rotatePhotoClockwise,
            ),
          ],
        ),
        Expanded(
          child: Stack(
            fit: StackFit.expand,
            children: [
              FutureBuilder<Uint8List>(
                future: photoBytes,
                builder: (context, snapshot) {
                  if (snapshot.hasData) {
                    return Transform.flip(
                      flipX: mirrored,
                      child: RotatedBox(
                        quarterTurns: rotationQuarterTurns,
                        child: Image.memory(
                          snapshot.data!,
                          fit: BoxFit.contain,
                        ),
                      ),
                    );
                  }
                  if (snapshot.hasError) {
                    return Center(
                      child: Text(localizations.cameraCaptureFailed),
                    );
                  }
                  return const Center(child: CircularProgressIndicator());
                },
              ),
              Positioned(
                left: 16,
                right: 16,
                bottom: 24,
                child: Row(
                  children: [
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: onRetake,
                        icon: const Icon(Icons.refresh),
                        label: Text(localizations.retakePhoto),
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: ElevatedButton.icon(
                        onPressed: onUse,
                        icon: const Icon(Icons.check),
                        label: Text(localizations.usePhoto),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class DocumentCornersOverlay extends StatelessWidget {
  const DocumentCornersOverlay({
    required this.corners,
    required this.imageWidth,
    required this.imageHeight,
    required this.rotationDegrees,
    required this.mirrored,
    super.key,
  });

  final DocumentCorners? corners;
  final int imageWidth;
  final int imageHeight;
  final int rotationDegrees;
  final bool mirrored;

  @override
  Widget build(BuildContext context) => CustomPaint(
    painter: _DocumentCornersPainter(
      corners: corners,
      imageWidth: imageWidth,
      imageHeight: imageHeight,
      rotationDegrees: rotationDegrees,
      mirrored: mirrored,
    ),
  );
}

class _DocumentCornersPainter extends CustomPainter {
  const _DocumentCornersPainter({
    required this.corners,
    required this.imageWidth,
    required this.imageHeight,
    required this.rotationDegrees,
    required this.mirrored,
  });

  final DocumentCorners? corners;
  final int imageWidth;
  final int imageHeight;
  final int rotationDegrees;
  final bool mirrored;

  @override
  void paint(Canvas canvas, Size size) {
    final detectedCorners = corners;
    if (detectedCorners == null || imageWidth <= 0 || imageHeight <= 0) {
      _paintGuide(canvas, size);
      return;
    }

    final radians = (rotationDegrees % 360) * pi / 180;
    final cosine = cos(radians).round();
    final sine = sin(radians).round();

    Point<double> map(Point<double> point) {
      var x = point.x / imageWidth;
      var y = point.y / imageHeight;
      final rotatedX = cosine == 1
          ? x
          : cosine == -1
          ? 1 - x
          : sine == 1
          ? 1 - y
          : y;
      final rotatedY = cosine == 1
          ? y
          : cosine == -1
          ? 1 - y
          : sine == 1
          ? x
          : 1 - x;
      x = mirrored ? 1 - rotatedX : rotatedX;
      y = rotatedY;
      return Point(x * size.width, y * size.height);
    }

    final points = detectedCorners.points.map(map).toList();
    final path = Path()..moveTo(points.first.x, points.first.y);
    for (final point in points.skip(1)) {
      path.lineTo(point.x, point.y);
    }
    path.close();

    canvas.drawPath(
      path,
      Paint()
        ..color = const Color(0xFF55E28A)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3
        ..strokeJoin = StrokeJoin.round,
    );
    for (final point in points) {
      canvas.drawCircle(
        Offset(point.x, point.y),
        5,
        Paint()..color = const Color(0xFF55E28A),
      );
    }
  }

  void _paintGuide(Canvas canvas, Size size) {
    const left = 0.10;
    const right = 0.90;
    const top = 0.12;
    const bottom = 0.88;
    const bracketLength = 34.0;
    final paint = Paint()
      ..color = Colors.white.withValues(alpha: 0.75)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;
    final x1 = size.width * left;
    final x2 = size.width * right;
    final y1 = size.height * top;
    final y2 = size.height * bottom;
    final path = Path()
      ..moveTo(x1, y1 + bracketLength)
      ..lineTo(x1, y1)
      ..lineTo(x1 + bracketLength, y1)
      ..moveTo(x2 - bracketLength, y1)
      ..lineTo(x2, y1)
      ..lineTo(x2, y1 + bracketLength)
      ..moveTo(x2, y2 - bracketLength)
      ..lineTo(x2, y2)
      ..lineTo(x2 - bracketLength, y2)
      ..moveTo(x1 + bracketLength, y2)
      ..lineTo(x1, y2)
      ..lineTo(x1, y2 - bracketLength);
    canvas.drawPath(path, paint);
  }

  @override
  bool shouldRepaint(covariant _DocumentCornersPainter oldDelegate) =>
      oldDelegate.corners?.points != corners?.points ||
      oldDelegate.imageWidth != imageWidth ||
      oldDelegate.imageHeight != imageHeight ||
      oldDelegate.rotationDegrees != rotationDegrees ||
      oldDelegate.mirrored != mirrored;
}

class CameraMessageView extends StatelessWidget {
  const CameraMessageView({
    required this.message,
    required this.onRetry,
    this.details,
    super.key,
  });

  final String message;
  final String? details;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    final localizations = AppLocalizations.of(context)!;
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.no_photography_outlined, size: 48),
            const SizedBox(height: 16),
            Text(message, textAlign: TextAlign.center),
            if (details != null && details!.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(details!, textAlign: TextAlign.center),
            ],
            if (onRetry != null) ...[
              const SizedBox(height: 16),
              OutlinedButton(
                onPressed: onRetry,
                child: Text(localizations.retry),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

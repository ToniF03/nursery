import 'dart:async';
import 'dart:math';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/document_scanner/document_scanner_pipeline.dart';
import 'package:nursery/core/document_scanner/processing/captured_image_processor.dart';
import 'package:nursery/core/document_scanner/processing/image_helper.dart';
import 'package:nursery/core/document_scanner/processing/image_transformer.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/models/document_corners.dart';
import 'package:nursery/screens/scanner/camera_screen_widgets.dart';

enum _ScannerFlashMode { off, capture, torch }

class _CameraOverlayState {
  const _CameraOverlayState({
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
}

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  CameraController? _controller;
  CameraController? _initializingController;
  CameraController? _disposingController;
  Future<void>? _cameraDisposal;
  XFile? _capturedPhoto;
  Future<Uint8List>? _capturedPhotoBytes;
  bool _isCapturedPhotoMirrored = false;
  int _capturedPhotoQuarterTurns = 0;
  String? _processingError;
  bool _isCapturing = false;
  bool _isChangingFlash = false;
  _ScannerFlashMode _flashMode = _ScannerFlashMode.off;
  bool _isFlashAvailable = false;
  bool _isInitializing = true;
  bool _isProcessingFrame = false;
  DocumentCorners? _documentCorners;
  int _frameWidth = 0;
  int _frameHeight = 0;
  DateTime? _lastCornersDetectedAt;
  int _frameProcessingGeneration = 0;
  DateTime? _lastProcessedFrameAt;
  String? _errorCode;
  String? _errorDetails;
  // Prevents delayed results from a previous initialization from
  // overwriting the state after a lifecycle change or a retry.
  int _initializationRequest = 0;
  final ValueNotifier<_CameraOverlayState?> _overlayState = ValueNotifier(null);

  bool get _isCameraSupported =>
      kIsWeb ||
      defaultTargetPlatform == TargetPlatform.android ||
      defaultTargetPlatform == TargetPlatform.iOS ||
      defaultTargetPlatform == TargetPlatform.windows;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);

    if (_isCameraSupported) {
      unawaited(_initializeCamera());
    } else {
      _isInitializing = false;
      _errorCode = 'unsupported';
    }
  }

  Future<void> _initializeCamera() async {
    final request = ++_initializationRequest;
    if (!_isInitializing || _errorCode != null) {
      setState(() {
        _isInitializing = true;
        _errorCode = null;
        _errorDetails = null;
        _processingError = null;
        _documentCorners = null;
        _lastCornersDetectedAt = null;
      });
    }

    CameraController? controller;
    try {
      final cameraDisposal = _cameraDisposal;
      if (cameraDisposal != null) {
        await cameraDisposal;
      }
      if (!mounted || request != _initializationRequest) return;

      final cameras = await availableCameras();
      if (!mounted || request != _initializationRequest) return;

      if (cameras.isEmpty) {
        setState(() {
          _errorCode = 'noCamera';
          _isInitializing = false;
        });
        return;
      }

      final backCameraIndex = cameras.indexWhere(
        (camera) => camera.lensDirection == CameraLensDirection.back,
      );
      // If there is no rear camera, the first available camera is used.
      final selectedCamera = cameras[backCameraIndex < 0 ? 0 : backCameraIndex];
      controller = CameraController(
        selectedCamera,
        ResolutionPreset.high,
        // Microphone access is not required for photo-only sessions.
        enableAudio: false,
      );
      _initializingController = controller;
      await controller.initialize();
      final isFlashAvailable = await _probeFlashAvailability(controller);

      if (!mounted || request != _initializationRequest) {
        if (identical(_initializingController, controller)) {
          _initializingController = null;
        }
        await _disposeCameraController(controller);
        return;
      }

      if (controller.supportsImageStreaming()) {
        await controller.startImageStream(_processCameraFrame);
      }

      if (!mounted || request != _initializationRequest) {
        if (identical(_initializingController, controller)) {
          _initializingController = null;
        }
        await _disposeCameraController(controller);
        return;
      }

      _initializingController = null;
      setState(() {
        _controller = controller;
        _isFlashAvailable = isFlashAvailable;
        _flashMode = _ScannerFlashMode.off;
        _isChangingFlash = false;
        _isInitializing = false;
      });
      _publishOverlay(controller);
    } on CameraException catch (error) {
      if (controller != null) {
        if (identical(_initializingController, controller)) {
          _initializingController = null;
        }
        await _disposeCameraController(controller);
      }
      if (!mounted || request != _initializationRequest) return;

      setState(() {
        _errorCode = error.code;
        _errorDetails = error.description;
        _isInitializing = false;
      });
    } on MissingPluginException catch (error) {
      if (controller != null) {
        if (identical(_initializingController, controller)) {
          _initializingController = null;
        }
        await _disposeCameraController(controller);
      }
      if (!mounted || request != _initializationRequest) return;

      setState(() {
        _errorCode = 'pluginUnavailable';
        _errorDetails = error.message;
        _isInitializing = false;
      });
    }
  }

  Future<bool> _probeFlashAvailability(CameraController controller) async {
    try {
      // Configuring always does not fire the flash until a photo is taken.
      // Requiring this mode to succeed avoids treating desktop plugins that
      // accept off as a no-op as flash-capable.
      await controller.setFlashMode(FlashMode.always);
      await controller.setFlashMode(FlashMode.off);
      return true;
    } catch (_) {
      // Leave supported cameras in the safe default mode after a partial probe.
      try {
        await controller.setFlashMode(FlashMode.off);
      } catch (_) {}
      return false;
    }
  }

  Future<void> _capturePhoto() async {
    final controller = _controller;
    // Prevents concurrent writes and reads using an invalid controller.
    if (controller == null || !controller.value.isInitialized || _isCapturing) {
      return;
    }

    setState(() {
      _isCapturing = true;
    });

    try {
      final photo = await controller.takePicture();
      final originalBytes = await photo.readAsBytes();
      final processedBytes =
          await compute(processCapturedDocument, <String, Object?>{
            'imageBytes': originalBytes,
            'fallbackCorners': _freshCornersForCapture(),
            'frameWidth': _frameWidth,
            'frameHeight': _frameHeight,
            'mirrorInput': defaultTargetPlatform == TargetPlatform.windows,
          });
      if (!mounted) return;

      setState(() {
        _capturedPhoto = photo;
        // Bytes funktionieren für die Vorschau plattformübergreifend, auch im Web.
        _capturedPhotoBytes = Future.value(processedBytes);
        _isCapturedPhotoMirrored = false;
        _capturedPhotoQuarterTurns = 0;
      });
      await _releaseCamera();
    } on CameraException {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(AppLocalizations.of(context)!.cameraCaptureFailed),
        ),
      );
    } on FormatException catch (error) {
      if (!mounted) return;
      if (kDebugMode) {
        debugPrint('Captured document processing failed: $error');
      }
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(AppLocalizations.of(context)!.cameraCaptureFailed),
        ),
      );
    } catch (error) {
      if (!mounted) return;
      if (kDebugMode) {
        debugPrint('Photo capture failed: $error');
      }
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(AppLocalizations.of(context)!.cameraCaptureFailed),
        ),
      );
    } finally {
      if (mounted) {
        setState(() {
          _isCapturing = false;
        });
      }
    }
  }

  Future<void> _toggleFlash() async {
    final controller = _controller;
    if (controller == null ||
        !controller.value.isInitialized ||
        _isCapturing ||
        _isChangingFlash) {
      return;
    }
    final nextMode = switch (_flashMode) {
      _ScannerFlashMode.off => _ScannerFlashMode.capture,
      _ScannerFlashMode.capture => _ScannerFlashMode.torch,
      _ScannerFlashMode.torch => _ScannerFlashMode.off,
    };
    final cameraFlashMode = switch (nextMode) {
      _ScannerFlashMode.off => FlashMode.off,
      _ScannerFlashMode.capture => FlashMode.always,
      _ScannerFlashMode.torch => FlashMode.torch,
    };

    setState(() {
      _isChangingFlash = true;
    });
    try {
      await controller.setFlashMode(cameraFlashMode);
      if (!mounted) return;
      setState(() {
        _flashMode = nextMode;
      });
    } on CameraException {
      if (!mounted) return;
      _handleFlashModeFailure(nextMode);
    } catch (_) {
      if (!mounted) return;
      _handleFlashModeFailure(nextMode);
    } finally {
      if (mounted) {
        setState(() {
          _isChangingFlash = false;
        });
      }
    }
  }

  void _handleFlashModeFailure(_ScannerFlashMode requestedMode) {
    final localizations = AppLocalizations.of(context)!;
    final message = requestedMode == _ScannerFlashMode.torch
        ? localizations.torchUnavailable
        : localizations.flashUnavailable;
    setState(() {
      if (requestedMode == _ScannerFlashMode.capture) {
        _isFlashAvailable = false;
        _flashMode = _ScannerFlashMode.off;
      }
    });
    ScaffoldMessenger.of(
      context,
    ).showSnackBar(SnackBar(content: Text(message)));
  }

  void _retakePhoto() {
    setState(() {
      _capturedPhoto = null;
      _capturedPhotoBytes = null;
      _isCapturedPhotoMirrored = false;
      _capturedPhotoQuarterTurns = 0;
      _processingError = null;
      _documentCorners = null;
      _lastCornersDetectedAt = null;
    });
    if (_isCameraSupported) {
      unawaited(_initializeCamera());
    }
  }

  void _mirrorCapturedPhoto() {
    setState(() {
      _isCapturedPhotoMirrored = !_isCapturedPhotoMirrored;
    });
  }

  void _rotateCapturedPhotoClockwise() {
    setState(() {
      _capturedPhotoQuarterTurns = (_capturedPhotoQuarterTurns + 1) % 4;
    });
  }

  void _rotateCapturedPhotoCounterClockwise() {
    setState(() {
      _capturedPhotoQuarterTurns = (_capturedPhotoQuarterTurns + 3) % 4;
    });
  }

  Future<void> _useCapturedPhoto() async {
    final shouldMirror = _isCapturedPhotoMirrored;
    final quarterTurns = _capturedPhotoQuarterTurns;
    final originalBytes = await _capturedPhotoBytes;
    if (originalBytes == null || !mounted) return;
    final bytes = shouldMirror || quarterTurns != 0
        ? await compute(transformImage, (
            imageBytes: originalBytes,
            flipHorizontal: shouldMirror,
            quarterTurns: quarterTurns,
          ))
        : originalBytes;
    if (!mounted) return;
    Navigator.of(context).pop<XFile>(
      XFile.fromData(
        bytes,
        mimeType: 'image/jpeg',
        name: 'scanned_document.jpg',
      ),
    );
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      if (_isCameraSupported &&
          _capturedPhoto == null &&
          _controller == null &&
          !_isInitializing) {
        unawaited(_initializeCamera());
      }
      return;
    }

    // Cameras must be released when you exit the app and reopened later.
    _initializationRequest++;
    _isInitializing = false;
    unawaited(_releaseCamera());
  }

  Future<void> _releaseCamera() {
    _frameProcessingGeneration++;
    final controller = _controller ?? _initializingController;
    _controller = null;
    _initializingController = null;
    if (controller != null) {
      return _disposeCameraController(controller);
    }
    return _cameraDisposal ?? Future<void>.value();
  }

  Future<void> _disposeCameraController(CameraController controller) {
    if (identical(_disposingController, controller)) {
      return _cameraDisposal!;
    }

    _disposingController = controller;
    late final Future<void> disposal;
    disposal = controller.dispose().whenComplete(() {
      if (identical(_cameraDisposal, disposal)) {
        _disposingController = null;
        _cameraDisposal = null;
      }
    });
    _cameraDisposal = disposal;
    return disposal;
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _initializationRequest++;
    unawaited(_releaseCamera());
    _overlayState.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final localizations = AppLocalizations.of(context)!;
    final controller = _controller;

    if (_capturedPhoto != null) {
      return Scaffold(
        appBar: AppBar(
          title: Text(localizations.scanDocument),
          backgroundColor: Colors.transparent,
        ),
        body: SafeArea(
          child: CapturedPhotoView(
            photoBytes: _capturedPhotoBytes,
            mirrored: _isCapturedPhotoMirrored,
            rotationQuarterTurns: _capturedPhotoQuarterTurns,
            onFlip: _mirrorCapturedPhoto,
            onRotateClockwise: _rotateCapturedPhotoClockwise,
            onRotateCounterClockwise: _rotateCapturedPhotoCounterClockwise,
            onRetake: _retakePhoto,
            onUse: () => unawaited(_useCapturedPhoto()),
          ),
        ),
      );
    }

    Widget content;
    if (_isInitializing) {
      content = const Center(child: CircularProgressIndicator());
    } else if (_errorCode != null) {
      final errorMessage = switch (_errorCode) {
        'unsupported' => localizations.cameraUnsupported,
        'noCamera' => localizations.cameraUnavailable,
        'CameraAccessDenied' ||
        'CameraAccessDeniedWithoutPrompt' ||
        'CameraAccessRestricted' => localizations.cameraAccessDenied,
        _ => localizations.cameraStartFailed,
      };
      content = CameraMessageView(
        message: errorMessage,
        details: _errorDetails,
        onRetry: _isCameraSupported
            ? () => unawaited(_initializeCamera())
            : null,
      );
    } else if (controller != null && controller.value.isInitialized) {
      final cameraPreview = CameraPreview(
        controller,
        child: ValueListenableBuilder<_CameraOverlayState?>(
          valueListenable: _overlayState,
          builder: (context, overlay, child) => IgnorePointer(
            child: DocumentCornersOverlay(
              corners: overlay?.corners,
              imageWidth: overlay?.imageWidth ?? 0,
              imageHeight: overlay?.imageHeight ?? 0,
              rotationDegrees:
                  overlay?.rotationDegrees ??
                  _previewRotationDegrees(controller),
              mirrored: overlay?.mirrored ?? _previewIsMirrored(controller),
            ),
          ),
        ),
      );
      final readablePreview = defaultTargetPlatform == TargetPlatform.windows
          ? Transform(
              alignment: Alignment.center,
              transform: Matrix4.diagonal3Values(-1, 1, 1),
              child: cameraPreview,
            )
          : cameraPreview;
      content = Center(
        child: Stack(
          children: [
            readablePreview,
            if (_processingError case final error?)
              Positioned(
                left: 16,
                top: 16,
                right: 184,
                child: Material(
                  color: Colors.black54,
                  borderRadius: BorderRadius.circular(8),
                  child: Padding(
                    padding: const EdgeInsets.all(8),
                    child: Text(
                      error,
                      style: const TextStyle(color: Colors.white),
                    ),
                  ),
                ),
              ),
          ],
        ),
      );
    } else {
      content = CameraMessageView(
        message: localizations.cameraStartFailed,
        onRetry: _isCameraSupported
            ? () => unawaited(_initializeCamera())
            : null,
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: Text(localizations.scanDocument),
        backgroundColor: Colors.transparent,
      ),
      body: SafeArea(
        child: Stack(
          fit: StackFit.expand,
          children: [
            content,
            if (controller != null && controller.value.isInitialized)
              Positioned(
                left: 0,
                right: 0,
                bottom: 24,
                child: Center(
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (_isFlashAvailable) ...[
                        Tooltip(
                          message: switch (_flashMode) {
                            _ScannerFlashMode.off => localizations.turnFlashOn,
                            _ScannerFlashMode.capture =>
                              localizations.turnTorchOn,
                            _ScannerFlashMode.torch =>
                              localizations.turnFlashOff,
                          },
                          child: FloatingActionButton.small(
                            heroTag: 'documentScannerFlash',
                            onPressed: _isCapturing || _isChangingFlash
                                ? null
                                : _toggleFlash,
                            child: _isChangingFlash
                                ? const SizedBox(
                                    width: 18,
                                    height: 18,
                                    child: CircularProgressIndicator(
                                      strokeWidth: 2,
                                    ),
                                  )
                                : Icon(switch (_flashMode) {
                                    _ScannerFlashMode.off => Icons.flash_off,
                                    _ScannerFlashMode.capture => Icons.flash_on,
                                    _ScannerFlashMode.torch =>
                                      Icons.flashlight_on,
                                  }),
                          ),
                        ),
                        const SizedBox(width: 16),
                      ],
                      Tooltip(
                        message: localizations.takePhoto,
                        child: FloatingActionButton(
                          heroTag: 'documentScannerCapture',
                          onPressed: _isCapturing || _isChangingFlash
                              ? null
                              : _capturePhoto,
                          child: _isCapturing
                              ? const SizedBox(
                                  width: 24,
                                  height: 24,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                  ),
                                )
                              : const Icon(Icons.camera_alt),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Future<void> _processCameraFrame(CameraImage frame) async {
    if (frame.width <= 0 || frame.height <= 0) {
      _reportProcessingError('Camera returned invalid frame dimensions.');
      return;
    }

    switch (frame.format.group) {
      case ImageFormatGroup.yuv420:
      case ImageFormatGroup.nv21:
      case ImageFormatGroup.bgra8888:
        break;
      default:
        _reportProcessingError(
          'Unsupported camera image format: ${frame.format.group}.',
        );
        return;
    }

    final now = DateTime.now();
    if (_isProcessingFrame ||
        _processingError != null ||
        (_lastProcessedFrameAt != null &&
            now.difference(_lastProcessedFrameAt!) <
                const Duration(milliseconds: 200))) {
      return;
    }

    _isProcessingFrame = true;
    _lastProcessedFrameAt = now;
    final generation = _frameProcessingGeneration;

    try {
      final sampled = cameraImageToGrayscaleFrame(frame, maxDimension: 360);
      final corners = await compute(detectSampledDocumentFrame, {
        'pixels': sampled.pixels,
        'width': sampled.width,
        'height': sampled.height,
        'sourceWidth': sampled.sourceWidth,
        'sourceHeight': sampled.sourceHeight,
      });
      if (mounted && generation == _frameProcessingGeneration) {
        final now = DateTime.now();
        final heldCorners =
            _documentCorners != null &&
            _lastCornersDetectedAt != null &&
            now.difference(_lastCornersDetectedAt!) <
                const Duration(milliseconds: 1500);
        if (corners != null) {
          _documentCorners = _stabilizeCorners(
            _documentCorners,
            corners,
            frame.width,
            frame.height,
          );
          _lastCornersDetectedAt = now;
        } else if (!heldCorners) {
          _documentCorners = null;
        }
        _frameWidth = frame.width;
        _frameHeight = frame.height;
        final controller = _controller;
        if (controller != null) _publishOverlay(controller);
      }
    } on FormatException catch (error) {
      _reportProcessingError(error.message);
    } finally {
      _isProcessingFrame = false;
    }
  }

  void _publishOverlay(CameraController controller) {
    _overlayState.value = _CameraOverlayState(
      corners: _documentCorners,
      imageWidth: _frameWidth,
      imageHeight: _frameHeight,
      rotationDegrees: _previewRotationDegrees(controller),
      mirrored: _previewIsMirrored(controller),
    );
  }

  bool _previewIsMirrored(CameraController controller) =>
      defaultTargetPlatform == TargetPlatform.windows ||
      (controller.description.lensDirection == CameraLensDirection.front &&
          defaultTargetPlatform != TargetPlatform.linux &&
          defaultTargetPlatform != TargetPlatform.macOS);

  int _previewRotationDegrees(CameraController controller) {
    if (defaultTargetPlatform == TargetPlatform.windows ||
        defaultTargetPlatform == TargetPlatform.linux ||
        defaultTargetPlatform == TargetPlatform.macOS ||
        kIsWeb) {
      return 0;
    }
    final deviceDegrees = switch (controller.value.deviceOrientation) {
      DeviceOrientation.portraitUp => 0,
      DeviceOrientation.landscapeRight => 90,
      DeviceOrientation.portraitDown => 180,
      DeviceOrientation.landscapeLeft => 270,
    };
    final sensorDegrees = controller.description.sensorOrientation;
    if (controller.description.lensDirection == CameraLensDirection.front) {
      return (sensorDegrees + deviceDegrees) % 360;
    }
    return (sensorDegrees - deviceDegrees + 360) % 360;
  }

  List<double>? _freshCornersForCapture() {
    final corners = _documentCorners;
    final detectedAt = _lastCornersDetectedAt;
    if (corners == null ||
        detectedAt == null ||
        _frameWidth <= 0 ||
        _frameHeight <= 0) {
      return null;
    }
    if (DateTime.now().difference(detectedAt) > const Duration(seconds: 2)) {
      return null;
    }
    return corners.points.expand((point) => [point.x, point.y]).toList();
  }

  DocumentCorners _stabilizeCorners(
    DocumentCorners? previous,
    DocumentCorners current,
    int width,
    int height,
  ) {
    if (previous == null || width <= 0 || height <= 0) return current;
    final diagonal = sqrt(width * width + height * height);
    final averageMovement =
        List.generate(4, (index) {
          final oldPoint = previous.points[index];
          final newPoint = current.points[index];
          return sqrt(
            pow(newPoint.x - oldPoint.x, 2) + pow(newPoint.y - oldPoint.y, 2),
          );
        }).reduce((a, b) => a + b) /
        4;
    if (averageMovement > diagonal * 0.2) return current;

    Point<double> blend(Point<double> oldPoint, Point<double> newPoint) =>
        Point(
          oldPoint.x * 0.65 + newPoint.x * 0.35,
          oldPoint.y * 0.65 + newPoint.y * 0.35,
        );
    return DocumentCorners(
      topLeft: blend(previous.topLeft, current.topLeft),
      topRight: blend(previous.topRight, current.topRight),
      bottomRight: blend(previous.bottomRight, current.bottomRight),
      bottomLeft: blend(previous.bottomLeft, current.bottomLeft),
    );
  }

  void _reportProcessingError(String error) {
    if (!mounted || _processingError != null) return;
    if (kDebugMode) {
      debugPrint('Document frame processing failed: $error');
    }
    setState(() {
      _processingError = error;
    });
  }
}

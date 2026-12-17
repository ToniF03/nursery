import 'package:material_ui/material_ui.dart';

class VerticalFadeScrollViewer extends StatefulWidget {
  final List<Widget> children;
  final double fadeHeight; // Width ratio of the fade effect (0.15 = 15%)
  final double
  fadeRampDistance; // Scroll distance in pixels to smoothly fade in/out
  final EdgeInsetsGeometry
  padding; // Optional padding for the scrollable content

  const VerticalFadeScrollViewer({
    super.key,
    required this.children,
    this.fadeHeight = 0.15,
    this.fadeRampDistance = 40.0,
    this.padding = EdgeInsets.zero,
  });

  @override
  State<VerticalFadeScrollViewer> createState() =>
      _VerticalFadeScrollViewerState();
}

class _VerticalFadeScrollViewerState extends State<VerticalFadeScrollViewer> {
  final ScrollController _controller = ScrollController();
  double _topStop = 0.0;
  double _bottomStop = 1.0;

  @override
  void initState() {
    super.initState();
    _controller.addListener(_updateScrollState);
    WidgetsBinding.instance.addPostFrameCallback((_) => _updateScrollState());
  }

  // Re-evaluate scroll bounds when children change dynamically
  @override
  void didUpdateWidget(covariant VerticalFadeScrollViewer oldWidget) {
    super.didUpdateWidget(oldWidget);
    WidgetsBinding.instance.addPostFrameCallback((_) => _updateScrollState());
  }

  void _updateScrollState() {
    if (!_controller.hasClients) return;
    final position = _controller.position;
    if (!position.hasContentDimensions) return;

    final maxScroll = position.maxScrollExtent;
    final currentScroll = position.pixels;

    if (maxScroll <= 0) {
      if (_topStop != 0.0 || _bottomStop != 1.0) {
        setState(() {
          _topStop = 0.0;
          _bottomStop = 1.0;
        });
      }
      return;
    }

    // Clamp scroll offset to handle negative/excessive values during bounce overscroll
    final clampedScroll = currentScroll.clamp(0.0, maxScroll);

    // Smoothly interpolate from 0.0 to 1.0 over the first [fadeRampDistance] pixels
    final topFactor = (clampedScroll / widget.fadeRampDistance).clamp(0.0, 1.0);
    // Smoothly interpolate from 0.0 to 1.0 over the last [fadeRampDistance] pixels
    final bottomFactor = ((maxScroll - clampedScroll) / widget.fadeRampDistance)
        .clamp(0.0, 1.0);

    final newTopStop = widget.fadeHeight * topFactor;
    final newBottomStop = 1.0 - (widget.fadeHeight * bottomFactor);

    // Only trigger a rebuild if the gradient visibly changes
    if ((newTopStop - _topStop).abs() > 0.005 ||
        (newBottomStop - _bottomStop).abs() > 0.005) {
      setState(() {
        _topStop = newTopStop;
        _bottomStop = newBottomStop;
      });
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return NotificationListener<ScrollMetricsNotification>(
      // Update fade when viewport size changes (e.g. window resize)
      onNotification: (_) {
        _updateScrollState();
        return false;
      },
      child: ShaderMask(
        shaderCallback: (Rect bounds) {
          return LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: const [
              Colors.transparent,
              Colors.white,
              Colors.white,
              Colors.transparent,
            ],
            // When _topStop == 0.0, the transparent region has zero width (no fade)
            stops: [0.0, _topStop, _bottomStop, 1.0],
          ).createShader(bounds);
        },
        blendMode: BlendMode.dstIn,
        child: SingleChildScrollView(
          controller: _controller,
          // Enables elastic overscroll bounce across all platforms (including desktop/Android)
          physics: const BouncingScrollPhysics(
            parent: AlwaysScrollableScrollPhysics(),
          ),
          child: Padding(padding: widget.padding, child: Column(children: widget.children)),
        ),
      ),
    );
  }
}

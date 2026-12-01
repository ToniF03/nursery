import 'dart:math' as math;

import 'package:flutter/rendering.dart';
import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/l10n/app_localizations.dart';

class DashboardTimeline extends StatefulWidget {
  const DashboardTimeline({super.key});

  @override
  State<DashboardTimeline> createState() => _DashboardTimelineState();
}

class _DashboardTimelineState extends State<DashboardTimeline> {
  final ScrollController _scrollController = ScrollController();
  final GlobalKey _currentItemKey = GlobalKey();
  bool _hasUserScrolled = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _focusCurrentItem());
  }

  void _focusCurrentItem() {
    if (_hasUserScrolled) return;
    final currentItemContext = _currentItemKey.currentContext;
    if (currentItemContext == null || !_scrollController.hasClients) return;
    final renderObject = currentItemContext.findRenderObject();
    if (renderObject == null) return;

    _scrollController.position.ensureVisible(renderObject, alignment: 0.5);
  }

  @override
  void dispose() {
    _scrollController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final localizations = AppLocalizations.of(context)!;
    final items = [
      (time: '14:15', label: localizations.now, icon: null, isActive: true),
      (
        time: '15:00',
        label: localizations.medPass,
        icon: Icons.medication_outlined,
        isActive: false,
      ),
      (
        time: '16:30',
        label: localizations.round,
        icon: Icons.medical_services_outlined,
        isActive: false,
      ),
      (
        time: '21:45',
        label: localizations.shiftHandover,
        icon: Icons.swap_horiz,
        isActive: false,
      ),
    ];
    const textStyle = TextStyle(fontSize: 13);
    final textScaler = MediaQuery.textScalerOf(context);
    final textDirection = Directionality.of(context);
    final minimumItemWidth = items.fold<double>(3 * layoutPadding + 24, (
      width,
      item,
    ) {
      final labelPainter = TextPainter(
        text: TextSpan(text: item.label, style: textStyle),
        textDirection: textDirection,
        textScaler: textScaler,
      )..layout();
      final timePainter = TextPainter(
        text: TextSpan(text: item.time, style: textStyle),
        textDirection: textDirection,
        textScaler: textScaler,
      )..layout();
      return math.max(
        width,
        math.max(labelPainter.width, timePainter.width) + 24,
      );
    });

    return Padding(
      padding: EdgeInsets.all(layoutPadding),
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 20, horizontal: 16),
        
        child: LayoutBuilder(
          builder: (context, constraints) {
            final itemWidth = math.max(
              minimumItemWidth,
              constraints.maxWidth / items.length,
            );
            final contentWidth = itemWidth * items.length;
            final canScroll = contentWidth > constraints.maxWidth;

            return NotificationListener<UserScrollNotification>(
              onNotification: (notification) {
                if (notification.direction != ScrollDirection.idle) {
                  _hasUserScrolled = true;
                }
                return false;
              },
              child: SingleChildScrollView(
                controller: _scrollController,
                scrollDirection: Axis.horizontal,
                physics: canScroll
                    ? const BouncingScrollPhysics(
                        parent: AlwaysScrollableScrollPhysics(),
                      )
                    : const NeverScrollableScrollPhysics(),
                child: SizedBox(
                  width: contentWidth,
                  child: Stack(
                    alignment: Alignment.topCenter,
                    children: [
                      Positioned(
                        top: 1.5 * layoutPadding,
                        left: itemWidth / 2,
                        right: itemWidth / 2,
                        child: Container(
                          height: 2,
                          color: const Color(0xFFD6E2F5),
                        ),
                      ),
                      Positioned(
                        top: 1.5 * layoutPadding,
                        left: itemWidth / 2,
                        right: itemWidth / 2,
                        child: FractionallySizedBox(
                          widthFactor: 0.25,
                          alignment: Alignment.centerLeft,
                          child: Container(
                            height: 2,
                            color: const Color(0xFF0A2239),
                          ),
                        ),
                      ),
                      Row(
                        children: items
                            .map(
                              (item) => SizedBox(
                                key: item.isActive ? _currentItemKey : null,
                                width: itemWidth,
                                child: Center(child: _buildNode(item)),
                              ),
                            )
                            .toList(),
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

Widget _buildNode(
  ({String time, String label, IconData? icon, bool isActive}) item,
) {
  return Column(
    mainAxisSize: MainAxisSize.min,
    children: [
      Container(
        width: 3 * layoutPadding,
        height: 3 * layoutPadding,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          color: item.isActive
              ? const Color(0xFF0A2239)
              : const Color(0xFFD6E2F5),
        ),
        child: Center(
          child: item.isActive
              ? Container(
                  width: layoutPadding,
                  height: layoutPadding,
                  decoration: const BoxDecoration(
                    shape: BoxShape.circle,
                    color: Colors.white,
                  ),
                )
              : Icon(
                  item.icon,
                  color: const Color(0xFF334155),
                  size: 2 * layoutPadding,
                ),
        ),
      ),
      const SizedBox(height: 10),
      Text(
        item.time,
        style: const TextStyle(
          fontWeight: FontWeight.bold,
          fontSize: 13,
          color: Color(0xFF0F172A),
        ),
      ),
      const SizedBox(height: 2),
      Text(
        item.label,
        style: const TextStyle(fontSize: 13, color: Color(0xFF64748B)),
      ),
    ],
  );
}

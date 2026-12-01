import 'package:material_ui/material_ui.dart';
import 'package:nursery/core/app_layout_state.dart';
import 'package:nursery/l10n/app_localizations.dart';
import 'package:nursery/models/demo_employee.dart';

class StaffCard extends StatelessWidget {
  final DemoEmployee employee;
  final VoidCallback? onTap;

  const StaffCard({
    super.key,
    required this.employee,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final avatarUrl = employee.avatarUrl;

    return Padding(
      padding: EdgeInsets.all(0.5 * layoutPadding),
      child: Material(
        color: Colors.white,
        borderRadius: BorderRadius.circular(1.5 * layoutPadding),
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(1.5 * layoutPadding),
          child: Padding(
            padding: EdgeInsets.all(layoutPadding / 2),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Stack(
                  clipBehavior: Clip.none,
                  children: [
                    CircleAvatar(
                      backgroundColor: Colors.transparent,
                      child: avatarUrl == null
                          ? const Icon(
                              Icons.account_circle,
                              size: 40,
                              color: Color(0xFF64748B),
                            )
                          : ClipOval(
                              child: Image.network(
                                avatarUrl,
                                width: 40,
                                height: 40,
                                fit: BoxFit.cover,
                                frameBuilder:
                                    (
                                      context,
                                      child,
                                      frame,
                                      wasSynchronouslyLoaded,
                                    ) => wasSynchronouslyLoaded || frame != null
                                    ? child
                                    : const Icon(
                                        Icons.account_circle,
                                        size: 40,
                                        color: Color(0xFF64748B),
                                      ),
                                errorBuilder: (context, error, stackTrace) =>
                                    const Icon(
                                      Icons.account_circle,
                                      size: 40,
                                      color: Color(0xFF64748B),
                                    ),
                              ),
                            ),
                    ),
                    Positioned(
                      right: -1,
                      bottom: -1,
                      child: Container(
                        width: 12,
                        height: 12,
                        decoration: BoxDecoration(
                          color: Colors.green,
                          shape: BoxShape.circle,
                          border: Border.all(color: Colors.white, width: 2),
                        ),
                      ),
                    ),
                  ],
                ),
                SizedBox(width: layoutPadding),
                Column(
                  children: [
                    Text(
                      '${employee.firstName} ${employee.lastName}',
                      style: const TextStyle(fontWeight: FontWeight.w500),
                    ),
                    Text(AppLocalizations.of(context)!.online),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

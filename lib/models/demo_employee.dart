class DemoEmployee {
  const DemoEmployee({
    required this.firstName,
    required this.lastName,
    required this.role,
    required this.company,
    required this.birthday,
  });

  final String firstName;
  final String lastName;
  final String role;
  final String company;
  final DateTime birthday;

  String get fullName => '$firstName $lastName';
}

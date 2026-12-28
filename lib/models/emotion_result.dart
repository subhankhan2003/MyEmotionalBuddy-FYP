class EmotionResult {
  final String modality;
  final String emotion;
  final double confidence;
  final Map<String, double> scores;
  final String modelName;
  final DateTime createdAt;

  const EmotionResult({
    required this.modality,
    required this.emotion,
    required this.confidence,
    required this.scores,
    required this.modelName,
    required this.createdAt,
  });

  factory EmotionResult.fromJson(Map<String, dynamic> json) {
    final rawScores = json['scores'];
    if (rawScores is! Map) {
      throw const FormatException('Emotion response has no score map.');
    }

    final scores = <String, double>{};
    for (final entry in rawScores.entries) {
      final value = entry.value;
      if (value is! num || value < 0 || value > 1) {
        throw const FormatException('Emotion response contains an invalid score.');
      }
      scores[entry.key.toString()] = value.toDouble();
    }

    final confidence = json['confidence'];
    final createdAt = json['created_at'];
    if (json['modality'] is! String ||
        json['emotion'] is! String ||
        confidence is! num ||
        confidence < 0 ||
        confidence > 1 ||
        json['model_name'] is! String ||
        createdAt is! String) {
      throw const FormatException('Emotion response has an invalid shape.');
    }

    return EmotionResult(
      modality: json['modality'] as String,
      emotion: json['emotion'] as String,
      confidence: confidence.toDouble(),
      scores: scores,
      modelName: json['model_name'] as String,
      createdAt: DateTime.parse(createdAt).toUtc(),
    );
  }
}
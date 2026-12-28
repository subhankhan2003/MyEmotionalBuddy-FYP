import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:http/http.dart' as http;

import '../models/emotion_result.dart';
import 'mongodb_service.dart';

class EmotionApiException implements Exception {
  final String message;
  final int? statusCode;

  const EmotionApiException(this.message, {this.statusCode});

  @override
  String toString() => message;
}

class EmotionApiService {
  static const _requestTimeout = Duration(seconds: 90);
  static final http.Client _sharedClient = http.Client();
  final http.Client _client;

  EmotionApiService({http.Client? client})
      : _client = client ?? _sharedClient;

  Future<String> _authorizationHeader() async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) {
      throw const EmotionApiException('Please sign in before analyzing emotion.');
    }
    final token = await user.getIdToken();
    if (token == null || token.isEmpty) {
      throw const EmotionApiException('Unable to retrieve Firebase ID token.');
    }
    return 'Bearer $token';
  }

  Future<EmotionResult> predictText(String text) async {
    final token = await _authorizationHeader();
    final uri = Uri.parse('${MongoDBService.baseUrl}/emotion/text');
    try {
      final response = await _client
          .post(
            uri,
            headers: {
              'Authorization': token,
              'Content-Type': 'application/json',
              'Accept': 'application/json',
            },
            body: jsonEncode({'text': text}),
          )
          .timeout(_requestTimeout);
      return _parsePrediction(response);
    } on TimeoutException {
      throw const EmotionApiException('Emotion analysis timed out.');
    } on http.ClientException catch (error) {
      throw EmotionApiException('Could not reach the emotion service: $error');
    }
  }

  Future<EmotionResult> predictImage(
    Uint8List bytes, {
    required String filename,
  }) =>
      _predictMultipart('/emotion/face', 'image', bytes, filename);

  Future<EmotionResult> predictAudio(
    Uint8List bytes, {
    required String filename,
  }) =>
      _predictMultipart('/emotion/voice', 'audio', bytes, filename);

  Future<EmotionResult> _predictMultipart(
    String path,
    String field,
    Uint8List bytes,
    String filename,
  ) async {
    if (bytes.isEmpty) {
      throw const EmotionApiException('Selected media file is empty.');
    }
    final token = await _authorizationHeader();
    final request = http.MultipartRequest(
      'POST',
      Uri.parse('${MongoDBService.baseUrl}$path'),
    )
      ..headers['Authorization'] = token
      ..headers['Accept'] = 'application/json'
      ..files.add(http.MultipartFile.fromBytes(
        field,
        bytes,
        filename: filename,
      ));
    try {
      final streamed =
          await _client.send(request).timeout(_requestTimeout);
      final response =
          await http.Response.fromStream(streamed).timeout(_requestTimeout);
      return _parsePrediction(response);
    } on TimeoutException {
      throw const EmotionApiException('Media emotion analysis timed out.');
    } on http.ClientException catch (error) {
      throw EmotionApiException('Could not reach the emotion service: $error');
    }
  }

  Future<Map<String, dynamic>> health() async {
    final uri = Uri.parse('${MongoDBService.baseUrl}/emotion/health');
    try {
      final response = await _client
          .get(uri, headers: const {'Accept': 'application/json'})
          .timeout(const Duration(seconds: 15));
      if (response.statusCode != 200) {
        throw EmotionApiException(
          'Emotion service health check failed (${response.statusCode}).',
          statusCode: response.statusCode,
        );
      }
      final decoded = jsonDecode(response.body);
      if (decoded is! Map<String, dynamic>) {
        throw const FormatException('Invalid emotion health response.');
      }
      return decoded;
    } on TimeoutException {
      throw const EmotionApiException('Emotion service health check timed out.');
    } on http.ClientException catch (error) {
      throw EmotionApiException('Could not reach the emotion service: $error');
    }
  }

  EmotionResult _parsePrediction(http.Response response) {
    if (response.statusCode < 200 || response.statusCode >= 300) {
      String detail = 'Emotion analysis failed (${response.statusCode}).';
      try {
        final decoded = jsonDecode(response.body);
        if (decoded is Map && decoded['detail'] is String) {
          detail = decoded['detail'] as String;
        }
      } on FormatException {
        // Use the status-based message when the server did not return JSON.
      }
      throw EmotionApiException(detail, statusCode: response.statusCode);
    }
    final decoded = jsonDecode(response.body);
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('Invalid emotion prediction response.');
    }
    return EmotionResult.fromJson(decoded);
  }
}
const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// .tflite uzantısını varlık (asset) olarak tanıması için ekliyoruz
config.resolver.assetExts.push('tflite');

module.exports = config;
/**
 * Stage 5a Exporter barrel.
 *
 * NOTE: Browser/Vite UI modules should import directly from `./webCodecsMp4.js`
 * so native Node filesystem/process utilities in `./ffmpegOptional.js` are not
 * pulled into browser bundles.
 */

export {
  AVC_VIDEO_CODEC_CANDIDATES,
  clampExportFps,
  EXPORT_RESOLUTION_SPECS,
  exportProjectToMp4,
  isSupportedExportFps,
  isSupportedExportResolution,
  MP4_AUDIO_CODEC_CANDIDATES,
  probeSupportedAudioCodec,
  probeSupportedVideoCodec,
  reportExportErrorToServer,
  resolveExportResolution,
  sanitizeExportFilename,
  triggerBlobDownload,
  uploadExportToServer,
  validateExportFps,
  type ExportPhase,
  type ExportProgressInfo,
  type ExportResolutionSpec,
  type ProbedAudioCodec,
  type ProjectExportOptions,
  type ProjectExportResult,
} from './webCodecsMp4.js';

export {
  detectFfmpegTools,
  encodePngSequenceWithFfmpeg,
  inspectMp4Container,
  inspectMp4File,
  probeMediaWithFfprobe,
  type DetectFfmpegOptions,
  type FfmpegEncodeSequenceOptions,
  type FfmpegEncodeSequenceResult,
  type FfmpegToolsDetection,
  type FfprobeAudioStreamInfo,
  type FfprobeMediaResult,
  type FfprobeVideoStreamInfo,
  type Mp4AtomInfo,
  type Mp4ContainerInspection,
} from './ffmpegOptional.js';

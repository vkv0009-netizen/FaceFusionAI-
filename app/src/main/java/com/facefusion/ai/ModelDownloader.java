
package com.facefusion.ai;

import android.content.Context;
import android.util.Log;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.Arrays;
import java.util.List;

public class ModelDownloader {

    private static final String TAG = "ModelDownloader";
    private static final int MAX_RETRIES = 5;

    private static final List<String> DET_MODEL_URLS = Arrays.asList(
        "https://huggingface.co/leonelhs/insightface/resolve/main/det_10g.onnx"
    );

    private static final List<String> REC_MODEL_URLS = Arrays.asList(
        "https://huggingface.co/leonelhs/insightface/resolve/main/w600k_r50.onnx"
    );

    private static final List<String> SWAP_MODEL_URLS = Arrays.asList(
        "https://huggingface.co/leonelhs/insightface/resolve/main/inswapper_128.onnx",
        "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
    );

    public interface DownloadCallback {
        void onProgress(String modelName, int progress);
        void onComplete(String modelName);
        void onError(String modelName, String error);
    }

    private final Context context;
    private DownloadCallback callback;

    public ModelDownloader(Context context) {
        this.context = context.getApplicationContext();
    }

    public void setCallback(DownloadCallback callback) {
        this.callback = callback;
    }

    private File getModelDirectory() {
        File directory = new File(context.getFilesDir(), "models");

        if (!directory.exists() && !directory.mkdirs()) {
            throw new IllegalStateException(
                "Could not create model directory."
            );
        }

        return directory;
    }

    private long getMinExpectedSize(String modelName) {
        switch (modelName) {
            case "det_10g.onnx":
                return 10L * 1024L * 1024L;

            case "w600k_r50.onnx":
                return 100L * 1024L * 1024L;

            case "inswapper_128.onnx":
                return 500L * 1024L * 1024L;

            default:
                return 1L;
        }
    }

    private List<String> getUrlsForModel(String modelName) {
        switch (modelName) {
            case "det_10g.onnx":
                return DET_MODEL_URLS;

            case "w600k_r50.onnx":
                return REC_MODEL_URLS;

            case "inswapper_128.onnx":
                return SWAP_MODEL_URLS;

            default:
                return null;
        }
    }

    public synchronized File getModelFile(String modelName)
            throws Exception {

        File directory = getModelDirectory();
        File destination = new File(directory, modelName);
        File partial = new File(directory, modelName + ".part");

        long minimumSize = getMinExpectedSize(modelName);

        if (destination.exists() &&
                destination.length() >= minimumSize) {

            Log.d(TAG, modelName + " already downloaded.");
            return destination;
        }

        if (destination.exists()) {
            destination.delete();
        }

        List<String> urls = getUrlsForModel(modelName);

        if (urls == null || urls.isEmpty()) {
            throw new Exception("Unknown model: " + modelName);
        }

        Exception lastError = null;

        for (String url : urls) {
            try {
                downloadWithRetry(url, partial, modelName);

                if (!partial.exists() ||
                        partial.length() < minimumSize) {

                    throw new Exception(
                        "Downloaded model is incomplete. Size: " +
                        (partial.exists() ? partial.length() : 0)
                    );
                }

                if (destination.exists() && !destination.delete()) {
                    throw new Exception(
                        "Could not replace existing model."
                    );
                }

                if (!partial.renameTo(destination)) {
                    throw new Exception(
                        "Could not finalize downloaded model."
                    );
                }

                if (callback != null) {
                    callback.onComplete(modelName);
                }

                Log.d(TAG, "Model ready: " + destination.getAbsolutePath());

                return destination;

            } catch (Exception e) {
                lastError = e;
                Log.e(TAG, "Download failed: " + modelName, e);
            }
        }

        String message = lastError != null
                ? lastError.getMessage()
                : "Unknown download error";

        if (callback != null) {
            callback.onError(modelName, message);
        }

        throw new Exception(
            "Could not download " + modelName + ": " + message
        );
    }

    private void downloadWithRetry(
            String url,
            File partial,
            String modelName
    ) throws Exception {

        Exception lastError = null;

        for (int attempt = 1; attempt <= MAX_RETRIES; attempt++) {
            try {
                downloadSingleAttempt(url, partial, modelName);
                return;

            } catch (Exception e) {
                lastError = e;

                Log.w(
                    TAG,
                    "Attempt " + attempt + " failed for " + modelName,
                    e
                );

                if (attempt < MAX_RETRIES) {
                    try {
                        Thread.sleep(1500L * attempt);
                    } catch (InterruptedException interrupted) {
                        Thread.currentThread().interrupt();
                        throw new Exception("Download interrupted.");
                    }
                }
            }
        }

        throw new Exception(
            "Download failed after retries: " +
            (lastError != null ? lastError.getMessage() : "Unknown error")
        );
    }

    private void downloadSingleAttempt(
            String urlString,
            File partial,
            String modelName
    ) throws Exception {

        long existingLength = partial.exists()
                ? partial.length()
                : 0L;

        HttpURLConnection connection = openConnection(
            urlString,
            existingLength
        );

        InputStream input = null;
        FileOutputStream output = null;

        try {
            int response = connection.getResponseCode();

            boolean append = response == HttpURLConnection.HTTP_PARTIAL;

            if (response == HttpURLConnection.HTTP_OK) {
                append = false;
                existingLength = 0L;
            } else if (!append) {
                throw new Exception(
                    "Server returned HTTP " + response
                );
            }

            long contentLength = connection.getContentLengthLong();
            long totalLength = contentLength > 0
                    ? contentLength + existingLength
                    : -1L;

            input = new BufferedInputStream(
                connection.getInputStream()
            );

            output = new FileOutputStream(partial, append);

            byte[] buffer = new byte[64 * 1024];
            long downloaded = existingLength;
            int count;
            int lastProgress = -1;

            while ((count = input.read(buffer)) != -1) {
                output.write(buffer, 0, count);
                downloaded += count;

                if (totalLength > 0 && callback != null) {
                    int progress = (int) Math.min(
                        100L,
                        downloaded * 100L / totalLength
                    );

                    if (progress != lastProgress) {
                        callback.onProgress(modelName, progress);
                        lastProgress = progress;
                    }
                }
            }

            output.flush();

            if (totalLength > 0 && downloaded < totalLength) {
                throw new Exception(
                    "Connection ended before download completed."
                );
            }

        } finally {
            if (output != null) {
                try {
                    output.close();
                } catch (Exception ignored) {
                }
            }

            if (input != null) {
                try {
                    input.close();
                } catch (Exception ignored) {
                }
            }

            connection.disconnect();
        }
    }

    private HttpURLConnection openConnection(
            String urlString,
            long existingLength
    ) throws Exception {

        String currentUrl = urlString;

        for (int redirects = 0; redirects < 10; redirects++) {
            URL url = new URL(currentUrl);

            HttpURLConnection connection =
                    (HttpURLConnection) url.openConnection();

            connection.setInstanceFollowRedirects(false);
            connection.setConnectTimeout(60000);
            connection.setReadTimeout(120000);
            connection.setRequestProperty("User-Agent", "FaceFusionAI");
            connection.setRequestProperty("Accept-Encoding", "identity");

            if (existingLength > 0) {
                connection.setRequestProperty(
                    "Range",
                    "bytes=" + existingLength + "-"
                );
            }

            int response = connection.getResponseCode();

            if (response == 301 ||
                    response == 302 ||
                    response == 303 ||
                    response == 307 ||
                    response == 308) {

                String location = connection.getHeaderField("Location");
                connection.disconnect();

                if (location == null || location.isEmpty()) {
                    throw new Exception("Redirect has no destination.");
                }

                currentUrl = new URL(url, location).toExternalForm();
                continue;
            }

            if (response == 416) {
                connection.disconnect();

                if (existingLength > 0) {
                    throw new Exception(
                        "Invalid resume position; retry from a fresh download."
                    );
                }
            }

            return connection;
        }

        throw new Exception("Too many HTTP redirects.");
    }

    public boolean areAllModelsDownloaded() {
        try {
            File directory = getModelDirectory();

            String[] names = {
                "det_10g.onnx",
                "w600k_r50.onnx",
                "inswapper_128.onnx"
            };

            for (String name : names) {
                File file = new File(directory, name);

                if (!file.exists() ||
                        file.length() < getMinExpectedSize(name)) {
                    return false;
                }
            }

            return true;

        } catch (Exception e) {
            return false;
        }
    }

    public long getTotalModelSize() {
        try {
            File directory = getModelDirectory();

            String[] names = {
                "det_10g.onnx",
                "w600k_r50.onnx",
                "inswapper_128.onnx"
            };

            long total = 0L;

            for (String name : names) {
                File file = new File(directory, name);

                if (file.exists()) {
                    total += file.length();
                }
            }

            return total / (1024L * 1024L);

        } catch (Exception e) {
            return 0L;
        }
    }

    public void clearCache() {
        try {
            File directory = getModelDirectory();

            String[] names = {
                "det_10g.onnx",
                "w600k_r50.onnx",
                "inswapper_128.onnx"
            };

            for (String name : names) {
                new File(directory, name).delete();
                new File(directory, name + ".part").delete();
            }

        } catch (Exception e) {
            Log.e(TAG, "Could not clear model cache.", e);
        }
    }
}

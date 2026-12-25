using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;

/// <summary>
/// Streams a Unity Camera as a low-latency HTTP MJPEG feed on loopback
/// (http://127.0.0.1:23459/stream.mjpg) so OpenCV VideoCapture in Python can
/// read FPVCamera frames directly as the RC car's eyes.
/// Supports supersampled offscreen rendering (2x -> exact 4x SSAA downsample),
/// async GPU readback, and background JPEG encoding so Unity's main thread
/// stays smooth. Restores camera.targetTexture immediately after each render.
/// </summary>
public class FpvCameraMjpegStreamer : MonoBehaviour
{
    [Header("Camera & Stream")]
    public Camera fpvCamera;
    public int listenPort = 23459;
    public int streamWidth = 960;
    public int streamHeight = 540;
    [Range(1, 2)] public int supersample = 1;
    [Range(5f, 60f)] public float targetFps = 30f;
    [Range(40, 98)] public int jpegQuality = 88;
    public bool useAsyncReadback = true;
    public bool flipVertical = false;
    public bool forceAnisotropicFiltering = true;
    public bool autoStart = true;

    public bool IsStreaming { get; private set; }
    public int ConnectedClients => Interlocked.CompareExchange(ref _clientCount, 0, 0);
    public float ActualStreamFps { get; private set; }
    public string Resolution => $"{streamWidth}x{streamHeight}";
    public string StreamUrl => $"http://127.0.0.1:{listenPort}/stream.mjpg";

    private RenderTexture _renderRt;
    private RenderTexture _outRt;
    private Texture2D _readbackTex;
    private int _allocWidth;
    private int _allocHeight;
    private int _allocSupersample;
    private float _lastCaptureTime = -100f;
    private int _fpsFrameCount;
    private Stopwatch _fpsWatch;
    private int _pendingReadbacks;

    private volatile int _cachedJpegQuality = 88;
    private volatile bool _cachedFlipVertical = false;

    private readonly object _encodeLock = new object();
    private byte[] _pendingRawRgb;
    private int _pendingRawW;
    private int _pendingRawH;
    private readonly AutoResetEvent _encodeEvent = new AutoResetEvent(false);
    private Thread _encodeThread;

    private readonly object _frameLock = new object();
    private byte[] _latestJpeg;
    private long _frameSeq;
    private readonly ManualResetEventSlim _frameEvent = new ManualResetEventSlim(false);

    private TcpListener _listener;
    private Thread _acceptThread;
    private volatile bool _running;
    private int _clientCount;
    private readonly object _clientsLock = new object();
    private readonly List<TcpClient> _activeClients = new List<TcpClient>();

    private void Awake()
    {
        if (forceAnisotropicFiltering)
            QualitySettings.anisotropicFiltering = AnisotropicFiltering.ForceEnable;

        if (fpvCamera == null)
            fpvCamera = GetComponentInChildren<Camera>(true);
    }

    private void Start()
    {
        if (autoStart)
            StartStreaming();
    }

    public void StartStreaming()
    {
        if (_running)
            return;

        if (fpvCamera == null)
            fpvCamera = GetComponentInChildren<Camera>(true);

        if (fpvCamera == null)
        {
            Debug.LogWarning("[FpvCameraMjpegStreamer] No FPV Camera assigned.");
            return;
        }

        AllocateBuffers();

        _fpsWatch = Stopwatch.StartNew();
        _fpsFrameCount = 0;
        _lastCaptureTime = -100f;
        _pendingReadbacks = 0;
        _cachedJpegQuality = Mathf.Clamp(jpegQuality, 40, 98);
        _cachedFlipVertical = flipVertical;
        _running = true;

        _encodeThread = new Thread(EncodeLoop)
        {
            Name = "FpvMjpegEncode",
            IsBackground = true
        };
        _encodeThread.Start();

        try
        {
            _listener = new TcpListener(IPAddress.Loopback, listenPort);
            _listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            _listener.Start(4);

            _acceptThread = new Thread(AcceptLoop)
            {
                Name = "FpvMjpegAccept",
                IsBackground = true
            };
            _acceptThread.Start();
            IsStreaming = true;
            Debug.Log($"[FpvCameraMjpegStreamer] Streaming MJPEG at {StreamUrl} ({_allocWidth}x{_allocHeight}, SS={_allocSupersample}x, q={_cachedJpegQuality}, async={useAsyncReadback && SystemInfo.supportsAsyncGPUReadback} @ {targetFps:0} fps)");
        }
        catch (Exception ex)
        {
            _running = false;
            IsStreaming = false;
            _encodeEvent.Set();
            if (_encodeThread != null && _encodeThread.IsAlive)
            {
                try { _encodeThread.Join(300); } catch { /* ignore */ }
            }
            _encodeThread = null;
            ReleaseBuffers();
            Debug.LogError($"[FpvCameraMjpegStreamer] Failed to bind port {listenPort}: {ex.Message}");
        }
    }

    public void StopStreaming()
    {
        _running = false;
        IsStreaming = false;
        _frameEvent.Set();
        _encodeEvent.Set();

        try { _listener?.Stop(); } catch { /* ignore shutdown errors */ }
        _listener = null;

        lock (_clientsLock)
        {
            for (int i = 0; i < _activeClients.Count; i++)
            {
                try { _activeClients[i].Close(); } catch { /* ignore */ }
            }
            _activeClients.Clear();
        }

        if (_acceptThread != null && _acceptThread.IsAlive)
        {
            try { _acceptThread.Join(300); } catch { /* ignore */ }
        }
        _acceptThread = null;

        // Wait for any in-flight GPU readbacks before releasing RenderTextures
        if (SystemInfo.supportsAsyncGPUReadback)
        {
            try { AsyncGPUReadback.WaitAllRequests(); } catch { /* ignore shutdown errors */ }
        }
        _pendingReadbacks = 0;

        if (_encodeThread != null && _encodeThread.IsAlive)
        {
            try { _encodeThread.Join(300); } catch { /* ignore */ }
        }
        _encodeThread = null;

        lock (_encodeLock)
        {
            _pendingRawRgb = null;
        }

        ReleaseBuffers();
    }

    private void AllocateBuffers()
    {
        ReleaseBuffers();
        int w = Mathf.Max(64, streamWidth);
        int h = Mathf.Max(64, streamHeight);
        int ss = Mathf.Clamp(supersample, 1, 2);

        _allocWidth = w;
        _allocHeight = h;
        _allocSupersample = ss;

        if (ss > 1)
        {
            _renderRt = new RenderTexture(w * ss, h * ss, 24, RenderTextureFormat.ARGB32)
            {
                name = "FPVCameraSupersampleRT",
                filterMode = FilterMode.Bilinear,
                antiAliasing = 1
            };
            _renderRt.Create();

            _outRt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32)
            {
                name = "FPVCameraStreamRT",
                filterMode = FilterMode.Bilinear,
                antiAliasing = 1
            };
            _outRt.Create();
        }
        else
        {
            _outRt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32)
            {
                name = "FPVCameraStreamRT",
                filterMode = FilterMode.Bilinear,
                antiAliasing = 1
            };
            _outRt.Create();
            _renderRt = _outRt;
        }

        _readbackTex = new Texture2D(w, h, TextureFormat.RGB24, mipChain: false)
        {
            name = "FPVCameraReadbackTex"
        };
    }

    private void ReleaseBuffers()
    {
        bool sameRt = ReferenceEquals(_renderRt, _outRt);
        if (_renderRt != null && !sameRt)
        {
            _renderRt.Release();
            Destroy(_renderRt);
        }
        _renderRt = null;

        if (_outRt != null)
        {
            _outRt.Release();
            Destroy(_outRt);
            _outRt = null;
        }

        if (_readbackTex != null)
        {
            Destroy(_readbackTex);
            _readbackTex = null;
        }
    }

    private void LateUpdate()
    {
        if (!_running || fpvCamera == null || _renderRt == null || _outRt == null)
            return;

        _cachedJpegQuality = Mathf.Clamp(jpegQuality, 40, 98);
        _cachedFlipVertical = flipVertical;

        // Always keep rendering when clients are connected (or capture 1 initial frame)
        bool hasClients = ConnectedClients > 0;
        if (!hasClients && _frameSeq > 0)
            return;

        bool canAsync = useAsyncReadback && SystemInfo.supportsAsyncGPUReadback;
        if (canAsync && _pendingReadbacks >= 1)
            return;

        float now = Time.unscaledTime;
        float minInterval = (1f / Mathf.Max(5f, targetFps)) * 0.85f;
        if (now - _lastCaptureTime < minInterval)
            return;

        _lastCaptureTime = now;
        CaptureFrame(canAsync);
    }

    private void CaptureFrame(bool canAsync)
    {
        RenderTexture prevCameraTarget = fpvCamera.targetTexture;
        try
        {
            fpvCamera.targetTexture = _renderRt;
            fpvCamera.Render();
        }
        finally
        {
            fpvCamera.targetTexture = prevCameraTarget;
        }

        if (_allocSupersample > 1 && _renderRt != _outRt)
            Graphics.Blit(_renderRt, _outRt);

        if (canAsync)
        {
            _pendingReadbacks++;
            AsyncGPUReadback.Request(_outRt, 0, TextureFormat.RGB24, OnReadback);
        }
        else if (_readbackTex != null)
        {
            RenderTexture prevActive = RenderTexture.active;
            try
            {
                RenderTexture.active = _outRt;
                _readbackTex.ReadPixels(new Rect(0, 0, _outRt.width, _outRt.height), 0, 0, false);
                _readbackTex.Apply(false, false);
            }
            finally
            {
                RenderTexture.active = prevActive;
            }

            NativeArray<byte> native = _readbackTex.GetRawTextureData<byte>();
            byte[] copy = new byte[native.Length];
            native.CopyTo(copy);
            EnqueueRawFrame(copy, _outRt.width, _outRt.height);
        }
    }

    private void OnReadback(AsyncGPUReadbackRequest req)
    {
        _pendingReadbacks = Mathf.Max(0, _pendingReadbacks - 1);
        if (!_running || req.hasError)
            return;

        NativeArray<byte> data = req.GetData<byte>();
        if (!data.IsCreated || data.Length == 0)
            return;

        byte[] copy = new byte[data.Length];
        data.CopyTo(copy);
        EnqueueRawFrame(copy, req.width, req.height);
    }

    private void EnqueueRawFrame(byte[] rgbBytes, int width, int height)
    {
        lock (_encodeLock)
        {
            _pendingRawRgb = rgbBytes;
            _pendingRawW = width;
            _pendingRawH = height;
        }
        _encodeEvent.Set();
    }

    private void EncodeLoop()
    {
        byte[] flipScratch = null;
        while (_running)
        {
            byte[] raw = null;
            int w = 0;
            int h = 0;

            lock (_encodeLock)
            {
                if (_pendingRawRgb != null)
                {
                    raw = _pendingRawRgb;
                    w = _pendingRawW;
                    h = _pendingRawH;
                    _pendingRawRgb = null;
                }
            }

            if (raw == null)
            {
                _encodeEvent.WaitOne(200);
                continue;
            }

            try
            {
                int rowBytes = w * 3;
                if (_cachedFlipVertical && h > 1 && raw.Length >= rowBytes * h)
                {
                    if (flipScratch == null || flipScratch.Length != raw.Length)
                        flipScratch = new byte[raw.Length];
                    for (int y = 0; y < h; y++)
                    {
                        Buffer.BlockCopy(raw, (h - 1 - y) * rowBytes, flipScratch, y * rowBytes, rowBytes);
                    }
                    raw = flipScratch;
                }

                byte[] jpg = ImageConversion.EncodeArrayToJPG(
                    raw,
                    GraphicsFormat.R8G8B8_SRGB,
                    (uint)w,
                    (uint)h,
                    0,
                    _cachedJpegQuality);

                if (jpg == null || jpg.Length == 0)
                    continue;

                lock (_frameLock)
                {
                    _latestJpeg = jpg;
                    _frameSeq++;
                    _frameEvent.Set();
                }

                _fpsFrameCount++;
                if (_fpsWatch != null && _fpsWatch.ElapsedMilliseconds >= 1000)
                {
                    ActualStreamFps = _fpsFrameCount * 1000f / Mathf.Max(1f, _fpsWatch.ElapsedMilliseconds);
                    _fpsFrameCount = 0;
                    _fpsWatch.Restart();
                }
            }
            catch (Exception ex)
            {
                if (_running)
                    Debug.LogWarning($"[FpvCameraMjpegStreamer] JPEG encode failed: {ex.Message}");
            }
        }
    }

    private void AcceptLoop()
    {
        while (_running)
        {
            TcpClient client = null;
            try
            {
                TcpListener listener = _listener;
                if (listener == null)
                    break;
                client = listener.AcceptTcpClient();
                client.NoDelay = true;
                client.SendTimeout = 2000;
                client.ReceiveTimeout = 2000;

                lock (_clientsLock)
                {
                    _activeClients.Add(client);
                }

                Thread clientThread = new Thread(() => ServeClient(client))
                {
                    Name = "FpvMjpegClient",
                    IsBackground = true
                };
                clientThread.Start();
            }
            catch (SocketException)
            {
                if (!_running) break;
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch
            {
                try { client?.Close(); } catch { /* ignore */ }
            }
        }
    }

    private void ServeClient(TcpClient client)
    {
        Interlocked.Increment(ref _clientCount);
        try
        {
            using (NetworkStream stream = client.GetStream())
            {
                // Drain HTTP request headers (non-blocking bounded read)
                byte[] reqBuf = new byte[1024];
                if (stream.CanRead)
                {
                    try
                    {
                        int n = stream.Read(reqBuf, 0, reqBuf.Length);
                        if (n <= 0)
                            return;
                    }
                    catch (IOException)
                    {
                        return;
                    }
                }

                string header =
                    "HTTP/1.1 200 OK\r\n" +
                    "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n" +
                    "Cache-Control: no-cache, no-store, must-revalidate\r\n" +
                    "Pragma: no-cache\r\n" +
                    "Connection: close\r\n\r\n";
                byte[] headerBytes = Encoding.ASCII.GetBytes(header);
                stream.Write(headerBytes, 0, headerBytes.Length);
                stream.Flush();

                long lastSentSeq = -1;
                byte[] boundaryEnd = Encoding.ASCII.GetBytes("\r\n");

                while (_running && client.Connected)
                {
                    byte[] jpeg = null;
                    long seq;

                    lock (_frameLock)
                    {
                        seq = _frameSeq;
                        if (seq != lastSentSeq && _latestJpeg != null)
                        {
                            jpeg = _latestJpeg;
                            lastSentSeq = seq;
                        }
                        else
                        {
                            _frameEvent.Reset();
                        }
                    }

                    if (jpeg == null)
                    {
                        _frameEvent.Wait(100);
                        continue;
                    }

                    string partHeader =
                        $"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {jpeg.Length}\r\n\r\n";
                    byte[] partHeaderBytes = Encoding.ASCII.GetBytes(partHeader);
                    stream.Write(partHeaderBytes, 0, partHeaderBytes.Length);
                    stream.Write(jpeg, 0, jpeg.Length);
                    stream.Write(boundaryEnd, 0, boundaryEnd.Length);
                    stream.Flush();
                }
            }
        }
        catch
        {
            // Client disconnected or socket closed during shutdown
        }
        finally
        {
            Interlocked.Decrement(ref _clientCount);
            lock (_clientsLock)
            {
                _activeClients.Remove(client);
            }
            try { client.Close(); } catch { /* ignore */ }
        }
    }

    private void OnDisable()
    {
        StopStreaming();
    }

    private void OnDestroy()
    {
        StopStreaming();
        _frameEvent.Dispose();
        _encodeEvent.Dispose();
    }

    private void OnApplicationQuit()
    {
        StopStreaming();
    }
}

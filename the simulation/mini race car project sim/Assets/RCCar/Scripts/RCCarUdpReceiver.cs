using System;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;
using Debug = UnityEngine.Debug;

/// <summary>
/// Receives the exact 16-byte UDP drive packets produced by
/// Assets/DrivepythoonCode/modular_driver/beginner_car_control.py:
///   byte[0..2]  = 0xCA 0x47 0xD5
///   byte[9]     = steering (0-255, trimmed center = 0x70 = 112)
///   byte[10]    = throttle (0-255, stop = 0x80 = 128)
///   byte[14]    = XOR checksum of bytes 9, 10, 11
///   byte[15]    = 0x99
/// </summary>
public class RCCarUdpReceiver : MonoBehaviour
{
    public int listenPort = 23458;
    public float commandTimeoutSeconds = 0.40f;
    public bool loopbackOnly = true;

    private readonly object _lock = new object();
    private int _steeringByte = 112; // 0x70 trimmed center in beginner_car_control.py
    private int _throttleByte = 128; // 0x80 stop
    private long _packetCount;
    private long _lastPacketTicks = -1;

    private UdpClient _udp;
    private Thread _rxThread;
    private volatile bool _running;
    private bool _loggedFirstPacket;

    public int LatestSteeringByte
    {
        get { lock (_lock) return _steeringByte; }
    }

    public int LatestThrottleByte
    {
        get { lock (_lock) return _throttleByte; }
    }

    public long PacketCount
    {
        get { lock (_lock) return _packetCount; }
    }

    public float SecondsSinceLastPacket
    {
        get
        {
            long ticks;
            lock (_lock) ticks = _lastPacketTicks;
            if (ticks < 0)
                return float.PositiveInfinity;
            long now = Stopwatch.GetTimestamp();
            return (float)(now - ticks) / Stopwatch.Frequency;
        }
    }

    public bool HasActiveLink => SecondsSinceLastPacket <= commandTimeoutSeconds;

    public void GetSnapshot(out int steeringByte, out int throttleByte, out bool active, out long packetCount)
    {
        lock (_lock)
        {
            steeringByte = _steeringByte;
            throttleByte = _throttleByte;
            packetCount = _packetCount;
            active = _lastPacketTicks >= 0 &&
                     ((double)(Stopwatch.GetTimestamp() - _lastPacketTicks) / Stopwatch.Frequency) <= commandTimeoutSeconds;
        }
    }

    private void OnEnable()
    {
        StartListening();
    }

    public void StartListening()
    {
        if (_running)
            return;

        try
        {
            _udp = new UdpClient();
            _udp.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            IPAddress bindAddr = loopbackOnly ? IPAddress.Loopback : IPAddress.Any;
            _udp.Client.Bind(new IPEndPoint(bindAddr, listenPort));
            _loggedFirstPacket = false;
            _running = true;

            _rxThread = new Thread(ReceiveLoop)
            {
                Name = "RCCarUdpRx",
                IsBackground = true
            };
            _rxThread.Start();
            Debug.Log($"[RCCarUdpReceiver] Listening for 16-byte RC drive packets on UDP {bindAddr}:{listenPort}");
        }
        catch (Exception ex)
        {
            _running = false;
            Debug.LogError($"[RCCarUdpReceiver] Failed to bind UDP port {listenPort}: {ex.Message}");
        }
    }

    public void StopListening()
    {
        _running = false;
        try { _udp?.Close(); } catch { /* ignore */ }
        _udp = null;

        if (_rxThread != null && _rxThread.IsAlive)
        {
            try { _rxThread.Join(300); } catch { /* ignore */ }
        }
        _rxThread = null;
    }

    private void ReceiveLoop()
    {
        IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
        while (_running)
        {
            try
            {
                UdpClient client = _udp;
                if (client == null)
                    break;

                byte[] data = client.Receive(ref remote);
                if (data == null || data.Length != 16)
                    continue;

                // Validate header, trailer, and XOR checksum (bytes 9, 10, 11 -> byte 14)
                if (data[0] != 0xCA || data[1] != 0x47 || data[2] != 0xD5 || data[15] != 0x99)
                    continue;

                byte expectedChecksum = (byte)(data[9] ^ data[10] ^ data[11]);
                if (data[14] != expectedChecksum)
                    continue;

                long nowTicks = Stopwatch.GetTimestamp();
                bool logFirst = false;
                lock (_lock)
                {
                    _steeringByte = data[9];
                    _throttleByte = data[10];
                    _packetCount++;
                    _lastPacketTicks = nowTicks;
                    if (!_loggedFirstPacket)
                    {
                        _loggedFirstPacket = true;
                        logFirst = true;
                    }
                }
                if (logFirst)
                    Debug.Log($"[RCCarUdpReceiver] First valid drive packet from {remote} (steer={data[9]}, thr={data[10]})");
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
                if (!_running) break;
            }
        }
    }

    private void OnDisable()
    {
        StopListening();
    }

    private void OnDestroy()
    {
        StopListening();
    }

    private void OnApplicationQuit()
    {
        StopListening();
    }
}

#include "udpcontroller.h"
#include <winsock2.h>
#include <ws2tcpip.h>
#include <chrono>
#include <iostream>
#include <condition_variable>
#pragma comment(lib, "ws2_32.lib")

namespace {
    std::thread recvThread;
    std::atomic<bool> running{ false };
    std::atomic<bool> connected{ false };
    std::mutex frameMutex;
    cv::Mat latestFrame; // BGR
    std::chrono::steady_clock::time_point lastFrameTime;
    std::mutex connMutex;

    SOCKET s = INVALID_SOCKET;
    std::string bound_ip;
    uint16_t bound_port = 0;
    bool find_jpeg_bounds(const std::vector<unsigned char>& buf, size_t& start_idx, size_t& end_idx) {
        start_idx = SIZE_MAX;
        end_idx = SIZE_MAX;
        for (size_t i = 0; i + 1 < buf.size(); ++i) {
            if (buf[i] == 0xFF && buf[i + 1] == 0xD8) { start_idx = i; break; }
        }
        if (start_idx == SIZE_MAX) return false;
        for (size_t i = start_idx + 2; i + 1 < buf.size(); ++i) {
            if (buf[i] == 0xFF && buf[i + 1] == 0xD9) { end_idx = i + 1; return true; }
        }
        return false;
    }
}

extern void UpdateNDIFrameReceived();

bool g_UDP::Start(const std::string& listen_ip, uint16_t port) {
    if (running.load()) return true;
    bound_ip = listen_ip;
    bound_port = port;

    // Init Winsock
    WSADATA wsaData;
    int iResult = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (iResult != 0) {
        std::cerr << "WSAStartup failed: " << iResult << std::endl;
        return false;
    }

    s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) {
        std::cerr << "socket() failed: " << WSAGetLastError() << std::endl;
        WSACleanup();
        return false;
    }

    char yes = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in si;
    ZeroMemory(&si, sizeof(si));
    si.sin_family = AF_INET;
    si.sin_port = htons(port);
    if (listen_ip.empty())
        si.sin_addr.s_addr = INADDR_ANY;
    else
        inet_pton(AF_INET, listen_ip.c_str(), &si.sin_addr);

    if (bind(s, (sockaddr*)&si, sizeof(si)) == SOCKET_ERROR) {
        std::cerr << "bind() failed: " << WSAGetLastError() << std::endl;
        closesocket(s);
        s = INVALID_SOCKET;
        WSACleanup();
        return false;
    }

    running.store(true);
    connected.store(true);
    lastFrameTime = std::chrono::steady_clock::now();

    recvThread = std::thread([=]() {
        std::vector<unsigned char> accum;
        accum.reserve(1024 * 1024);

        const int BUF_SZ = 64 * 1024;
        std::vector<unsigned char> buffer(BUF_SZ);

        while (running.load()) {
            sockaddr_in from;
            int fromlen = sizeof(from);
            int recvlen = recvfrom(s, reinterpret_cast<char*>(buffer.data()), BUF_SZ, 0, (sockaddr*)&from, &fromlen);
            if (recvlen == SOCKET_ERROR) {
                int err = WSAGetLastError();
                if (!running.load()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            if (recvlen > 0) {
                size_t old_size = accum.size();
                accum.insert(accum.end(), buffer.begin(), buffer.begin() + recvlen);
                while (true) {
                    size_t sidx, eidx;
                    if (!find_jpeg_bounds(accum, sidx, eidx)) break;
                    std::vector<unsigned char> jpeg(accum.begin() + sidx, accum.begin() + eidx + 1);
                    accum.erase(accum.begin(), accum.begin() + eidx + 1);
                    cv::Mat img = cv::imdecode(jpeg, cv::IMREAD_COLOR);
                    if (!img.empty()) {
                        {
                            std::lock_guard<std::mutex> lk(frameMutex);
                            latestFrame = img.clone();
                            lastFrameTime = std::chrono::steady_clock::now();
                        }
                        UpdateNDIFrameReceived();
                    }
                }
            }
            if (accum.size() > 5 * 1024 * 1024) {
                std::vector<unsigned char> tmp(accum.end() - 1024 * 1024, accum.end());
                accum.swap(tmp);
            }
        }

        });
    if (recvThread.joinable()) recvThread.detach();
    return true;
}

void g_UDP::Stop() {
    running.store(false);
    connected.store(false);
    if (s != INVALID_SOCKET) {
        closesocket(s);
        s = INVALID_SOCKET;
    }
    WSACleanup();
    std::lock_guard<std::mutex> lk(frameMutex);
    latestFrame.release();
}

bool g_UDP::IsConnected() {
    std::lock_guard<std::mutex> lk(frameMutex);
    if (latestFrame.empty()) return false;
    auto now = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastFrameTime).count();
    return ms < 3000;
}

cv::Mat g_UDP::GetLatestFrame() {
    std::lock_guard<std::mutex> lk(frameMutex);
    if (latestFrame.empty()) return cv::Mat();
    return latestFrame.clone();
}

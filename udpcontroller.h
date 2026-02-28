#pragma once
#include <atomic>
#include <thread>
#include <mutex>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

namespace g_UDP {
    bool Start(const std::string& listen_ip, uint16_t port);
    void Stop()
    bool IsConnected(); 
    cv::Mat GetLatestFrame(); 

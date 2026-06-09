#include <opencv2/opencv.hpp>
#include <iostream>
#include <queue>
#include <mutex>
#include <chrono>
#include <atomic>
#include <pthread.h>
#include <sys/stat.h>
using namespace std;


atomic<bool> shutdown(false);  
const string fileName = "output.avi";

template<typename T>
class pipe {
public:
    pipe(size_t m_maxSize) : m_maxSize(m_maxSize) {
        pthread_mutex_init(&m_mutex, nullptr);
        pthread_cond_init(&m_notEmpty, nullptr);
        pthread_cond_init(&m_notFull, nullptr);
    }

    ~pipe() {
        pthread_mutex_destroy(&m_mutex);
        pthread_cond_destroy(&m_notEmpty);
        pthread_cond_destroy(&m_notFull);
    }

    void push(T&& item) {
        pthread_mutex_lock(&m_mutex);
        while (m_queue.size() >= m_maxSize) {
            pthread_cond_wait(&m_notFull, &m_mutex);
        }
        m_queue.push(move(item));
        pthread_cond_signal(&m_notEmpty);
        pthread_mutex_unlock(&m_mutex);
    }

    T pop() {
        pthread_mutex_lock(&m_mutex);
    
        while (m_queue.empty() && !shutdown) {
            pthread_cond_wait(&m_notEmpty, &m_mutex);
        }
    
        if (m_queue.empty() && shutdown) {
            pthread_mutex_unlock(&m_mutex);
            return T{};
        }
    
        T item = move(m_queue.front());
        m_queue.pop();
    
        pthread_cond_signal(&m_notFull);
        pthread_mutex_unlock(&m_mutex);
        return item;
    }
    
    void stop_pipe() {
        pthread_mutex_lock(&m_mutex);
        pthread_cond_broadcast(&m_notEmpty);
        pthread_cond_broadcast(&m_notFull);
        pthread_mutex_unlock(&m_mutex);
    }
    
private:
    queue<T> m_queue;
    size_t m_maxSize;
    pthread_mutex_t m_mutex;
    pthread_cond_t m_notEmpty;
    pthread_cond_t m_notFull;
};

size_t fileSizeBytes(const string &path) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0)
        return st.st_size;
    return 0;
}

pipe<unique_ptr<cv::Mat>> inputProcessingQueue(250);
pipe<unique_ptr<cv::Mat>> processingOutputQueue(250);

void* inputThread(void*) {
    cv::VideoCapture cap(0);
    cv::Mat frame;
    cv::namedWindow("dummy", cv::WINDOW_NORMAL); // for stopping video non-block
    const size_t MAX_FILE_SIZE = 40ull * 1024 * 1024;
    while (true) {
        cap >> frame;
        if (frame.empty()) continue;
        if (cv::waitKey(1) == 27) break;
        
        size_t currentSize = fileSizeBytes(fileName);
        if ((currentSize > MAX_FILE_SIZE)) {
            cout << "Output file exceeded 40 MB or already exists. Stopping input." << endl;
            break;
        }
        
        auto pOut = make_unique<cv::Mat>(frame);
        inputProcessingQueue.push(move(pOut));
    }
    return nullptr;
}

void* processingThread(void*) {

    while (true) {
        auto pFrame = inputProcessingQueue.pop();
        if (!shutdown && !pFrame) {
            continue;
        }
        if (shutdown && !pFrame) {
            break;
        }
        cv::Mat &frame = *pFrame;
        cv::Mat gray;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::Mat gradX, gradY;
        cv::Sobel(gray, gradX, CV_16S, 1, 0, 3);
        cv::Sobel(gray, gradY, CV_16S, 0, 1, 3);
        cv::Mat absX, absY;
        cv::convertScaleAbs(gradX, absX);
        cv::convertScaleAbs(gradY, absY);
        cv::Mat edges;
        cv::addWeighted(absX, 0.5, absY, 0.5, 0, edges);

        auto pOut = make_unique<cv::Mat>(edges);
        processingOutputQueue.push(move(pOut));
    }
    return nullptr;
}

void* outputThread(void*) {
    cv::VideoWriter writer;
    bool isInitialized = false;
    int frameCount = 0;
    cv::Size expectedSize;
    auto startTime = chrono::high_resolution_clock::now(); //for declartion 
    double duration;
    while (true) {
        auto pFrame = processingOutputQueue.pop();
        if (!shutdown && !pFrame) {
            continue;
        }
        if (shutdown && !pFrame) {
            break;  
        }
        cv::Mat frame = *pFrame;
        if (!isInitialized) {
            int codec = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
            writer.open(fileName, codec, 16.0, frame.size(), true); 
            isInitialized = true;
            expectedSize = frame.size();
            startTime = chrono::high_resolution_clock::now();
        }

        if (frame.size() != expectedSize)
            cv::resize(frame, frame, expectedSize);

        cv::Mat out;
        cv::cvtColor(frame, out, cv::COLOR_GRAY2BGR);
        writer.write(out);
        frameCount++;

        auto currentTime = chrono::high_resolution_clock::now();
        duration = chrono::duration<double>(currentTime - startTime).count();
        
        
    }
    double avgFPS = frameCount / duration;
    cout << " Avg FPS: " << avgFPS << endl;
    writer.release();
    return nullptr;
}


void realFPSCalculator () {
    cv::VideoCapture cap(0);

    cv::Mat frame;
    int frameCount = 0;
    auto start = std::chrono::high_resolution_clock::now();
    while (frameCount < 300) {  
        cap >> frame;
        frameCount++;
    }
    auto end = std::chrono::high_resolution_clock::now();
    cap.release();
    
    double seconds = std::chrono::duration<double>(end - start).count();
    double fps = frameCount / seconds;
    cout << "Real camera FPS = " << fps << endl;

}

int main() {
    //realFPSCalculator();
    pthread_t t1, t2, t3;
    const int PROCESSOR_COUNT = 4; 
    vector<pthread_t> processors(PROCESSOR_COUNT);
    pthread_create(&t1, nullptr, inputThread, nullptr);
    for (int i = 0; i < PROCESSOR_COUNT; ++i) {
        pthread_create(&processors[i], nullptr, processingThread, nullptr);
    }
    pthread_create(&t3, nullptr, outputThread, nullptr);
    
    
    pthread_join(t1, nullptr);

    shutdown = true;

    inputProcessingQueue.stop_pipe();
    processingOutputQueue.stop_pipe();

    for (int i = 0; i < PROCESSOR_COUNT; ++i) {
        pthread_join(processors[i], nullptr);
    }
    pthread_join(t3, nullptr); 
    cout << "Num of threads: " << PROCESSOR_COUNT << endl;
    return 0;
    
    
}

#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>

int main(int argc, char** argv) {
    auto image = cv::imread(argc > 1 ? argv[1] :
        "data/processed/tmtv_3ch/images/test/DaNang_02_000001.png");
    if (image.empty()) return 1;
    cv::imshow("TMTV", image);
    cv::waitKey(0);
}

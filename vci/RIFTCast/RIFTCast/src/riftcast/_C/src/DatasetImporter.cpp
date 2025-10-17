#include <riftcast/DatasetImporter.h>

#include <DataStructure/TorchUtils.h>
#include <Network/NetworkUtils.h>

#include <iomanip>
#include <fstream>

#include <torch/torch.h>


#include <opencv2/opencv.hpp> 

#include <torch/torch.h>
#include <torch/nn/functional/vision.h>

#ifndef _WIN32
    #include <interceptor/client.h>
    #include <HTTPRequest.hpp>
#endif

using json = nlohmann::json;

namespace rift
{
DatasetHeader IO::readDatasetHeader(const nlohmann::json& data)
{
    DatasetHeader header;

    std::string type    = data["type"];
    std::string version = data.value("version", "1.0");
    header.version      = version;
    std::string major   = version.substr(0, version.find_first_of("."));

    if(major != "2")
    {
        ATCG_ERROR("Wrong version of dataset header. Got {0}, expected {1}!", version, "2.0");
        return header;
    }

    if(type == "ATCG")
    {
        header.type = DatasetHeader::DatasetType::ATCG;
    }
    else if(type == "VCI")
    {
        header.type = DatasetHeader::DatasetType::VCI;
    }
    else if(type == "Panoptic")
    {
        header.type = DatasetHeader::DatasetType::PANOPTIC;
    }
    else if(type == "TCP")
    {
        header.type = DatasetHeader::DatasetType::TCP;
    }
    else if(type == "VCI_REAL")
    {
        header.type = DatasetHeader::DatasetType::VCI_REAL;
    }
    else if(type == "VCI_REAL_TCP")
    {
        header.type = DatasetHeader::DatasetType::VCI_REAL_TCP;
    }
    else
    {
        ATCG_ERROR("Could not match {0} to a dataset type. Use either ATCG, VCI, or Panoptic as dataset type");
        return header;
    }

    header.name = data.value("name", "");
    if(data.contains("dataset"))
    {
        header.frame_count = data["dataset"].value("frame_count", 1);
        header.start_frame = data["dataset"].value("start_frame", 0);
        header.path        = data["dataset"]["path"];
        header.camera_path = data["dataset"]["camera_path"];
        if(data["dataset"].contains("to_world"))
        {
            std::vector<double> to_world_data = data["dataset"]["to_world"];
            header.to_world                   = glm::transpose(glm::make_mat4(to_world_data.data()));
        }
        header.flip_images = data["dataset"].value("flip_images", true);
        header.flip_masks  = data["dataset"].value("flip_masks", true);
    }

    if(data.contains("reconstructor"))
    {
        header.floor_offset       = data["reconstructor"].value("floor_offset", 0.0f);
        header.partial_masks      = data["reconstructor"].value("partial_masks", false);
        header.level              = data["reconstructor"].value("level", 10);
        header.reconstruction_gpu = data["reconstructor"].value("gpu", 1);
    }

    if(data.contains("server"))
    {
        header.server_ip   = data["server"].value("ip", "127.0.0.1");
        header.server_port = data["server"].value("port", 25565);
    }

    if(data.contains("volume"))
    {
        header.volume_scale    = data["volume"].value("scale", 1.0f);
        std::vector<float> pos = data["volume"]["position"];
        header.volume_position = glm::make_vec3(pos.data());
    }
    if(data.contains("capture_servers"))
    {
        header.trigger_ip         = data["capture_servers"].value("trigger", "");
        header.capture_server_ips = data["capture_servers"].value("ips", std::vector<std::string>());
    }

    if(data.contains("renderer"))
    {
        header.renderer_gpu = data["renderer"].value("gpu", 0);
    }

    if(data.contains("inpainting"))
    {
        header.enable_inpainting = data["inpainting"].value("enable", true);
        header.inpaint_path      = data["inpainting"].value("path", "");
    }

    return header;
}

DatasetHeader IO::readDatasetHeader(const std::string& path)
{
    json data;

    try
    {
        std::fstream f(path);
        data = json::parse(f);
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Failed to load meta file '{0}'\n   {1}", path.c_str(), e.what());
        return DatasetHeader();
    }

    return readDatasetHeader(data);
}

std::vector<torch::Tensor> DatasetImporter::getMasks(const torch::Tensor& valid)
{
    static float frame_id = start_frame();
    frame_id += _timer.elapsedSeconds() * 30.0f;
    _timer.reset();
    int frame = ((int)frame_id) % num_frames();
    return getMasks(frame, valid);
}

ATCGDatasetImporter::ATCGDatasetImporter(const DatasetHeader& header) : DatasetImporter(header)
{
    importCameras(header.camera_path);
}

ATCGDatasetImporter::~ATCGDatasetImporter() {}

std::vector<torch::Tensor> ATCGDatasetImporter::getMasks(const uint32_t frame_idx, const torch::Tensor& valid)
{
    // TODO
    return {};
}

std::vector<torch::Tensor> ATCGDatasetImporter::getNormals(const uint32_t frame_idx, const torch::Tensor& valid) {
    // TODO 
    return {};
}

std::vector<std::vector<uint8_t>> ATCGDatasetImporter::getImages(const uint32_t frame_idx, const torch::Tensor& valid)
{
    std::vector<std::vector<uint8_t>> filenames_rgb;
    // Load images
    // TODO
    // for(uint32_t ring = 0; ring < 3; ++ring)
    // {
    //     // Read input images
    //     for(uint32_t j = 0; j < 10; ++j)
    //     {
    //         filenames_rgb.push_back(_root_path + "/frame_" + std::to_string(frame_idx) + "/jpeg/Cam" +
    //                                 std::to_string(ring) + "_" + std::to_string(j) + ".jpeg");
    //         filenames_mask.push_back(_root_path + "/frame_" + std::to_string(frame_idx) + "/jpeg/Cam" +
    //                                  std::to_string(ring) + "_" + std::to_string(j) + "_mask.jpeg");
    //     }
    // }

    return filenames_rgb;
}


void ATCGDatasetImporter::importCameras(const std::string& camera_config)
{
    json data;

    try
    {
        std::fstream f(_root_path + "/" + camera_config);
        data = json::parse(f);
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Failed to load camera file '{0}'\n   {1}", (_root_path + "/" + camera_config).c_str(), e.what());
        return;
    }

    json camera_data = data["cameras"];
    std::vector<glm::mat4> host_view_projections;
    uint32_t i = 0;
    for(auto it = camera_data.begin(); it != camera_data.end(); ++it)
    {
        std::string name                   = (*it)["cameraModelName"];
        std::vector<double> extrinsic_data = (*it)["extrinsicParameters"];
        std::vector<double> intrinsic_data = (*it)["intrinsicParameters"]["cameraMatrix"];

        glm::mat4 extrinsic_matrix = glm::make_mat4(extrinsic_data.data());
        glm::mat4 intrinsic_matrix = glm::make_mat4(intrinsic_data.data());

        uint32_t width  = (*it)["intrinsicParameters"]["width"];
        uint32_t height = (*it)["intrinsicParameters"]["height"];
        _width          = width;
        _height         = height;

        float aspect_ratio = (float)width / (float)height;
        atcg::CameraExtrinsics extrinsics;
        atcg::CameraIntrinsics intrinsics;
        intrinsics.setAspectRatio(aspect_ratio);
        atcg::ref_ptr<atcg::PerspectiveCamera> cam = atcg::make_ref<atcg::PerspectiveCamera>(extrinsics, intrinsics);

        extrinsic_matrix = glm::inverse(extrinsic_matrix);
        extrinsic_matrix[3].y += _header.floor_offset;
        extrinsic_matrix = glm::inverse(extrinsic_matrix);

        cam->setView(extrinsic_matrix);
        cam->setProjection(intrinsic_matrix);
        _cameras.push_back(CameraData {name, width, height, i, cam});

        host_view_projections.push_back(cam->getViewProjection());
        ++i;
    }

    _view_projection_tensor = atcg::createHostTensorFromPointer((float*)host_view_projections.data(),
                                                                {(int)host_view_projections.size(), 4, 4})
                                  .to(torch::kCUDA);

    _view_projection_tensor = _view_projection_tensor.transpose(1, 2);

    _num_cameras = host_view_projections.size();
}

VCIDatasetImporter::VCIDatasetImporter(const DatasetHeader& header) : DatasetImporter(header)
{
    importCameras(header.camera_path);
    _timer.reset();
}

VCIDatasetImporter::~VCIDatasetImporter() {}


std::vector<torch::Tensor> VCIDatasetImporter::getMasks(const uint32_t frame_idx, const torch::Tensor& valid)
{
    std::vector<torch::Tensor> compressed(num_cameras());

    torch::Tensor host_valid = valid.to(torch::kCPU);
    int index                = 0;
    float total_size         = 0;
    for(int i = 0; i < num_cameras(); ++i)
    {
        if(host_valid.index({(int)i}).item<int>() == 0)
        {
            continue;
        }

        uint32_t id = _cameras[i].id;
        std::stringstream frame;
        frame << std::setfill('0') << std::setw(5) << frame_idx;
        std::string mask_path = _root_path + "/frame_" + frame.str() + "/mask/mask_" + std::to_string(id) + ".bin";
        std::ifstream fstream(mask_path, std::ios::in | std::ios::binary);

        // get its size:
        fstream.seekg(0, std::ios::end);
        std::streampos fileSize = fstream.tellg();
        fstream.seekg(0, std::ios::beg);

        total_size += fileSize;

        // read the data:
        std::vector<uint8_t> fileData(fileSize);
        torch::Tensor data =
            torch::empty({(int)(fileData.size() / sizeof(int32_t))}, atcg::TensorOptions::int32HostOptions());
        fstream.read((char*)data.data_ptr(), fileSize);

        compressed[index++] = data.cuda();
        if(index >= num_cameras()) break;
    }

    _mask_logger.logSample(total_size);

    _last_available_frame = frame_idx;
    return compressed;
}

std::vector<std::vector<uint8_t>> VCIDatasetImporter::getImages(const uint32_t frame_idx, const torch::Tensor& valid)
{
    int32_t num_valid = torch::sum(valid).item<int32_t>();
    std::vector<std::vector<uint8_t>> file_data(num_valid);
    torch::Tensor host_valid = valid.to(torch::kCPU);
    int index                = 0;
    float total_size         = 0;
    for(uint32_t i = 0; i < num_cameras(); ++i)
    {
        if(host_valid.index({(int)i}).item<int>() == 0)
        {
            continue;
        }

        uint32_t id = _cameras[i].id;
        std::stringstream frame;
        frame << std::setfill('0') << std::setw(5) << frame_idx;
        std::string path = _root_path + "/frame_" + frame.str() + "/rgb/rgb_" + std::to_string(id) + ".jpeg";

        std::ifstream input(path, std::ios::in | std::ios::binary | std::ios::ate);

        // Get the size
        std::streamsize file_size = input.tellg();
        input.seekg(0, std::ios::beg);

        total_size += file_size;

        // resize if buffer is too small
        if(file_data[index].size() < file_size)
        {
            file_data[index].resize(file_size);
        }
        if(!input.read((char*)file_data[index].data(), file_size))
        {
            ATCG_ERROR("JPEGDecoder: Cannot read from file: {0}", path);
        }

        ++index;
        if(index >= num_valid) break;
    }

    _rgb_logger.logSample(total_size);

    return file_data;
}

void VCIDatasetImporter::importCameras(const std::string& camera_config)
{
    json data;

    try
    {
        std::fstream f(_root_path + "/" + camera_config);
        data = json::parse(f);
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Failed to load camera file '{0}'\n   {1}", (_root_path + "/" + camera_config).c_str(), e.what());
        return;
    }

    json camera_data = data["cameras"];
    std::vector<glm::mat4> host_view_projections;
    uint32_t i = 0;
    for(auto it = camera_data.begin(); it != camera_data.end(); ++it)
    {
        uint32_t camera_id = (*it)["camera_id"];
        std::string name   = (*it)["camera_model_name"];

        if(name != "ximea_IMX530_RGB") continue;

        std::vector<double> extrinsics_data = (*it)["extrinsics"]["view_matrix"];
        std::vector<double> intrinsics_data = (*it)["intrinsics"]["camera_matrix"];

        std::vector<int> resolution = (*it)["intrinsics"]["resolution"];
        uint32_t width              = resolution[0] / 2;
        uint32_t height             = resolution[1] / 2;
        _width                      = width;
        _height                     = height;

        glm::mat4 extrinsic_matrix = glm::make_mat4(extrinsics_data.data());
        // extrinsic_matrix[2]        = -1.0f * extrinsic_matrix[2];
        extrinsic_matrix = glm::transpose(extrinsic_matrix);

        glm::mat4 inv_extrinsics = glm::inverse(extrinsic_matrix);
        glm::mat3 rotation       = glm::mat3(inv_extrinsics);
        glm::vec3 position       = glm::vec3(inv_extrinsics[3]);
        position.y += _header.floor_offset;

        glm::mat3 mi_to_gl(1);
        mi_to_gl[0][0] = -1.0f;

        extrinsic_matrix    = glm::mat4(mi_to_gl * glm::transpose(rotation) * mi_to_gl);
        extrinsic_matrix[3] = glm::vec4(-mi_to_gl * glm::transpose(rotation) * position, 1);

        float fx = (float)intrinsics_data[0] / 2.0f;
        float fy = (float)intrinsics_data[4] / 2.0f;
        float cx = (float)intrinsics_data[2] / 2.0f;
        float cy = (float)intrinsics_data[5] / 2.0f;
        float n  = 0.01f;
        float f  = 1000.0f;

        float optical_center_x = -1.0f * ((float)width - 2 * cx) / (float)width;
        float optical_center_y = ((float)height - 2.0f * cy) / (float)height;
        float fov_x            = -2.0f * glm::atan((float)width / (2.0f * fx));
        float fov_y            = -2.0f * glm::atan((float)height / (2.0f * fy));

        glm::mat4 intrinsic_matrix(0);
        intrinsic_matrix[0][0] = 2.0f * fx / (float)_width;
        intrinsic_matrix[1][1] = 2.0f * fy / (float)_height;
        intrinsic_matrix[0][2] = ((float)_width - 2.0f * cx) / ((float)_width);
        intrinsic_matrix[1][2] = (-(float)_height + 2.0f * cy) / ((float)_height);
        intrinsic_matrix[2][2] = -(f + n) / (f - n);
        intrinsic_matrix[2][3] = -(2.0f * f * n) / (f - n);
        intrinsic_matrix[3][2] = -1.0f;
        intrinsic_matrix       = glm::transpose(intrinsic_matrix);


        float aspect_ratio = (float)width / (float)height;
        atcg::CameraExtrinsics extrinsics;
        atcg::CameraIntrinsics intrinsics;
        intrinsics.setAspectRatio(aspect_ratio);
        atcg::ref_ptr<atcg::PerspectiveCamera> cam = atcg::make_ref<atcg::PerspectiveCamera>(extrinsics, intrinsics);

        cam->setView(extrinsic_matrix);
        cam->setProjection(intrinsic_matrix);
        _cameras.push_back(CameraData {name + std::to_string(camera_id), width, height, camera_id, cam});

        host_view_projections.push_back(cam->getViewProjection());
    }

    _view_projection_tensor = atcg::createHostTensorFromPointer((float*)host_view_projections.data(),
                                                                {(int)host_view_projections.size(), 4, 4})
                                  .to(torch::kCUDA);

    _view_projection_tensor = _view_projection_tensor.transpose(1, 2);

    _num_cameras = host_view_projections.size();
}

VCIRealDatasetImporter::VCIRealDatasetImporter(const DatasetHeader& header) : DatasetImporter(header)
{
    importCameras(header.camera_path);
}

VCIRealDatasetImporter::~VCIRealDatasetImporter() {}


std::vector<torch::Tensor> VCIRealDatasetImporter::getMasks(const uint32_t frame_idx, const torch::Tensor& valid)
{

    std::vector<torch::Tensor> compressed(num_cameras());

    torch::Tensor host_valid = valid.to(torch::kCPU);
    int index                = 0;
    float total_size         = 0;
    for(int i = 0; i < num_cameras(); ++i)
    {
        if(host_valid.index({(int)i}).item<int>() == 0)
        {
            continue;
        }

        uint32_t id = _cameras[i].id;
        std::stringstream frame;
        frame << std::setfill('0') << std::setw(5) << frame_idx;
        std::string mask_path = _root_path + "/frame_" + frame.str() + "/mask/mask_" + std::to_string(id) + ".bin";
        std::ifstream fstream(mask_path, std::ios::in | std::ios::binary);

        // get its size:
        fstream.seekg(0, std::ios::end);
        std::streampos fileSize = fstream.tellg();
        fstream.seekg(0, std::ios::beg);

        total_size += (float)fileSize;

        // read the data:
        std::vector<uint8_t> fileData(fileSize);
        torch::Tensor data =
            torch::empty({(int)(fileData.size() / sizeof(int32_t))}, atcg::TensorOptions::int32HostOptions());
        fstream.read((char*)data.data_ptr(), fileSize);

        compressed[index++] = data.cuda();
        if(index >= num_cameras()) break;
    }

    _last_available_frame = frame_idx;

    _mask_logger.logSample(total_size);

    return compressed;
}

std::vector<torch::Tensor> VCIRealDatasetImporter::getNormals(const uint32_t frame_idx, const torch::Tensor& valid) {
    
    std::vector<torch::Tensor> normals;
    normals.reserve(num_cameras());

    torch::Tensor host_valid = valid.to(torch::kCPU);
    float total_size = 0;

    // if (getenv("GEOWIZARD") != nullptr && std::string(getenv("GEOWIZARD")) == "1") {
    //     ATCG_INFO("Using Geowizard normals");
    // } else {
    //     ATCG_INFO("Using DSine normals");
    // }
    
    for (int i = 0; i < num_cameras(); ++i) {
        if (host_valid.index({i}).item<int>() == 0) {
            continue; // skip invalid cameras
        }

        uint32_t id = _cameras[i].id;
        
        // construct path
        std::stringstream frame;
        frame << std::setfill('0') << std::setw(5) << frame_idx;
        // here you can switch between geowizard and dsine normals
        std::string normal_path;
        if (getenv("GEOWIZARD") != nullptr && std::string(getenv("GEOWIZARD")) == "1") {
            // use geowizard normals
            normal_path = _root_path + "/frame_" + frame.str() + "/normal/rgb_" + std::to_string(id) + "_pred_colored.png";
        } else {
            // dsine normals
            normal_path = _root_path + "/frame_" + frame.str() + "/normal_dsine/rgb_" + std::to_string(id) + ".png";
        }

        auto image = atcg::IO::imread(normal_path, 1.0f); // disabled gamma correction 
        auto normal_tensor = image->data();

        normals.push_back(normal_tensor.to(torch::kCUDA));
        // total_size += image.total();
    }

    // _normal_logger.logSample(total_size);
    return normals;
}

std::vector<std::vector<uint8_t>> VCIRealDatasetImporter::getImages(const uint32_t frame_idx,
                                                                    const torch::Tensor& valid)
{
    int32_t num_valid = torch::sum(valid).item<int32_t>();
    std::vector<std::vector<uint8_t>> file_data(num_valid);
    torch::Tensor host_valid = valid.to(torch::kCPU);
    int index                = 0;
    float total_size         = 0;
    for(uint32_t i = 0; i < num_cameras(); ++i)
    {
        if(host_valid.index({(int)i}).item<int>() == 0)
        {
            continue;
        }

        uint32_t id = _cameras[i].id;
        std::stringstream frame;
        frame << std::setfill('0') << std::setw(5) << frame_idx;
        std::string path = _root_path + "/frame_" + frame.str() + "/rgb/rgb_" + std::to_string(id) + ".jpeg";

        std::ifstream input(path, std::ios::in | std::ios::binary | std::ios::ate);

        // Get the size
        std::streamsize file_size = input.tellg();
        input.seekg(0, std::ios::beg);
        // resize if buffer is too small
        if(file_data[index].size() < file_size)
        {
            file_data[index].resize(file_size);
        }
        if(!input.read((char*)file_data[index].data(), file_size))
        {
            ATCG_ERROR("JPEGDecoder: Cannot read from file: {0}", path);
        }

        total_size += file_size;

        ++index;
        if(index >= num_valid) break;
    }

    _rgb_logger.logSample(total_size);

    //_last_available_frame = frame_idx;
    return file_data;
}

void VCIRealDatasetImporter::importCameras(const std::string& camera_config)
{
    json data;

    try
    {
        std::fstream f(_root_path + "/" + camera_config);
        data = json::parse(f);
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Failed to load camera file '{0}'\n   {1}", (_root_path + "/" + camera_config).c_str(), e.what());
        return;
    }

    json camera_data = data["cameras"];
    std::vector<glm::mat4> host_view_projections;
    uint32_t i = 0;
    // TODO! adapt this 
    for(auto it = camera_data.begin(); it != camera_data.end(); ++it)
    {
        uint32_t camera_id = (*it)["camera_id"];
        std::string name   = (*it)["camera_model_name"];

        // if(name != "ximea_IMX530_RGB") continue;

        std::vector<double> extrinsics_data = (*it)["extrinsics"]["view_matrix"];
        std::vector<double> intrinsics_data = (*it)["intrinsics"]["camera_matrix"];

        std::vector<int> resolution = (*it)["intrinsics"]["resolution"];
        uint32_t width              = resolution[0];
        uint32_t height             = resolution[1];
        _width                      = width;
        _height                     = height;

        glm::mat4 extrinsic_matrix = glm::make_mat4(extrinsics_data.data());
        // extrinsic_matrix[2]        = -1.0f * extrinsic_matrix[2];
        extrinsic_matrix = glm::transpose(extrinsic_matrix);

        glm::mat4 inv_extrinsics = glm::inverse(extrinsic_matrix);
        glm::mat3 rotation       = glm::mat3(inv_extrinsics);
        glm::vec3 position       = glm::vec3(inv_extrinsics[3]);
        position.y += _header.floor_offset;

        glm::mat3 mi_to_gl(1);
        mi_to_gl[0][0] = 1.0f;
        mi_to_gl[1][1] = -1.0f;
        mi_to_gl[2][2] = -1.0f;

        extrinsic_matrix    = glm::mat4(mi_to_gl * glm::transpose(rotation) * mi_to_gl);
        extrinsic_matrix[3] = glm::vec4(-mi_to_gl * glm::transpose(rotation) * position, 1);

        extrinsic_matrix = extrinsic_matrix * _header.to_world;

        float fx = (float)intrinsics_data[0];
        float fy = (float)intrinsics_data[4];
        float cx = (float)intrinsics_data[2];
        float cy = (float)intrinsics_data[5];
        float n  = 0.01f;
        float f  = 1000.0f;

        float optical_center_x = -1.0f * ((float)width - 2 * cx) / (float)width;
        float optical_center_y = ((float)height - 2.0f * cy) / (float)height;
        float fov_x            = -2.0f * glm::atan((float)width / (2.0f * fx));
        float fov_y            = -2.0f * glm::atan((float)height / (2.0f * fy));

        glm::mat4 intrinsic_matrix(0);
        intrinsic_matrix[0][0] = 2.0f * fx / (float)_width;
        intrinsic_matrix[1][1] = 2.0f * fy / (float)_height;
        intrinsic_matrix[0][2] = ((float)_width - 2.0f * cx) / ((float)_width);
        intrinsic_matrix[1][2] = (-(float)_height + 2.0f * cy) / ((float)_height);
        intrinsic_matrix[2][2] = -(f + n) / (f - n);
        intrinsic_matrix[2][3] = -(2.0f * f * n) / (f - n);
        intrinsic_matrix[3][2] = -1.0f;
        intrinsic_matrix       = glm::transpose(intrinsic_matrix);


        float aspect_ratio = (float)width / (float)height;
        atcg::CameraExtrinsics extrinsics;
        atcg::CameraIntrinsics intrinsics;
        intrinsics.setAspectRatio(aspect_ratio);
        atcg::ref_ptr<atcg::PerspectiveCamera> cam = atcg::make_ref<atcg::PerspectiveCamera>(extrinsics, intrinsics);

        cam->setView(extrinsic_matrix);
        cam->setProjection(intrinsic_matrix);
        _cameras.push_back(CameraData {name + std::to_string(camera_id), width, height, camera_id, cam});

        host_view_projections.push_back(cam->getViewProjection());
    }

    _view_projection_tensor = atcg::createHostTensorFromPointer((float*)host_view_projections.data(),
                                                                {(int)host_view_projections.size(), 4, 4})
                                  .to(torch::kCUDA);

    _view_projection_tensor = _view_projection_tensor.transpose(1, 2);

    _num_cameras = host_view_projections.size();
}


#ifndef _WIN32
VCIRealTCPDatasetImporter::VCIRealTCPDatasetImporter(const DatasetHeader& header) : DatasetImporter(header)
{
    try
    {
        // you can pass http::InternetProtocol::V6 to Request to make an IPv6 request
        http::Request request {"http://" + _header.trigger_ip + "/off"};

        // send a get request
        const auto response = request.send("GET");
        ATCG_INFO("Trigger: {}", std::string {response.body.begin(), response.body.end()});    // print the result
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Error connecting to Trigger: {}", e.what());
    }

    for(auto& ip: header.capture_server_ips)
    {
        auto client = std::make_shared<vci::interceptor::Client>(ip, 2443);
        client->run(false);
        bool connected = client->wait_for_connection(5000);

        if(!connected)
        {
            ATCG_ERROR("Could not connect to VCI server: {0}", ip);
            continue;
        }
        ATCG_INFO("Connected to {}", ip);

        {
            json parameters_json;
            parameters_json["mode"] = "ring_buffer";
            auto parameters         = vci::interceptor::Payload::FromJson(parameters_json);

            std::vector<std::shared_ptr<vci::interceptor::Payload>> payloads;
            payloads.push_back(parameters);
            auto message = std::make_shared<vci::interceptor::MessageOut>("SWITCH_MODE", payloads);
            client->async_send(message)->wait();
        }

        {
            json parameters_json;
            parameters_json["threshold"] = 0.1f;
            auto parameters              = vci::interceptor::Payload::FromJson(parameters_json);

            std::vector<std::shared_ptr<vci::interceptor::Payload>> payloads;
            payloads.push_back(parameters);
            auto message = std::make_shared<vci::interceptor::MessageOut>("SET_THRESHOLD", payloads);
            client->async_send(message)->wait();
        }

        {
            json parameters_json;
            parameters_json["trigger_source"] = 1;
            auto parameters                   = vci::interceptor::Payload::FromJson(parameters_json);

            std::vector<std::shared_ptr<vci::interceptor::Payload>> payloads;
            payloads.push_back(parameters);
            auto message = std::make_shared<vci::interceptor::MessageOut>("SET_PARAMETERS", payloads);
            client->async_send(message)->wait();
        }

        {
            auto message = std::make_shared<vci::interceptor::MessageOut>("START");
            client->async_send(message)->wait();
        }

        _clients.push_back(client);
    }

    try
    {
        // you can pass http::InternetProtocol::V6 to Request to make an IPv6 request
        http::Request request {"http://" + _header.trigger_ip + "/on"};

        // send a get request
        const auto response = request.send("GET");
        ATCG_INFO("Trigger: {}", std::string {response.body.begin(), response.body.end()});    // print the result
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Error connecting to Trigger: {}", e.what());
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(5000));

    importCameras(header.camera_path);
}

VCIRealTCPDatasetImporter::~VCIRealTCPDatasetImporter() {}

std::vector<torch::Tensor> VCIRealTCPDatasetImporter::getMasks(const torch::Tensor& valid)
{
    std::vector<torch::Tensor> compressed;

    std::vector<std::shared_ptr<vci::interceptor::MessagePromise>> promises;
    auto message = std::make_shared<vci::interceptor::MessageOut>("STATUS");
    for(auto& client: _clients)
    {
        promises.push_back(client->async_send(message));
    }

    uint32_t best_frame = std::numeric_limits<uint32_t>::max();
    for(auto& promise: promises)
    {
        json response          = promise->wait()->payload()[0]->ToJson();
        uint32_t current_frame = response["frame_count"];
        best_frame             = std::min(current_frame, best_frame);
    }

    return getMasks(best_frame, valid);
}

std::vector<torch::Tensor> VCIRealTCPDatasetImporter::getNormals(const uint32_t frame_idx, const torch::Tensor& valid) {
    // TODO 
    return {};
}

std::vector<torch::Tensor> VCIRealTCPDatasetImporter::getMasks(const uint32_t frame_idx, const torch::Tensor& valid)
{
    std::vector<torch::Tensor> compressed;

    std::vector<std::shared_ptr<vci::interceptor::MessagePromise>> promises;

    json parameters_json;
    parameters_json["frame_idx"] = frame_idx;
    auto parameters              = vci::interceptor::Payload::FromJson(parameters_json);

    std::vector<std::shared_ptr<vci::interceptor::Payload>> payloads;
    payloads.push_back(parameters);
    auto message = std::make_shared<vci::interceptor::MessageOut>("GET_MATTES", payloads);

    for(auto& client: _clients)
    {
        promises.push_back(client->async_send(message));
    }

    float total_size = 0;
    for(auto& promise: promises)
    {
        auto response = promise->wait();
        for(auto it = response->payload().begin() + 1; it != response->payload().end(); ++it)
        {
            auto matte =
                atcg::createHostTensorFromPointer((int32_t*)(*it)->Data(), {(int)((*it)->Size() / sizeof(int32_t))})
                    .cuda();
            compressed.push_back(matte);
            total_size += (float)(*it)->Size();
        }
    }

    _mask_logger.logSample(total_size);
    _last_available_frame = frame_idx;

    return compressed;
}

std::vector<std::vector<uint8_t>> VCIRealTCPDatasetImporter::getImages(const uint32_t frame_idx,
                                                                       const torch::Tensor& valid)
{
    std::vector<std::vector<uint8_t>> file_data;

    std::vector<std::shared_ptr<vci::interceptor::MessagePromise>> promises;

    torch::Tensor host_valid = valid.to(torch::kCPU);
    auto chosen_cams =
        torch::arange((int)_camera_ids.size(), atcg::TensorOptions::int32HostOptions()).index({host_valid == 1});

    std::vector<std::shared_ptr<vci::interceptor::MessageOut>> messages;
    for(int i = 0; i < chosen_cams.numel(); ++i)
    {
        int32_t camera_id         = chosen_cams[i].item<int32_t>();
        std::string camera_id_str = _camera_ids[camera_id];

        auto& client = _client_lookup[camera_id_str];

        json parameters_json;
        parameters_json["frame_idx"]  = frame_idx;
        parameters_json["camera_ids"] = {camera_id_str};
        auto parameters               = vci::interceptor::Payload::FromJson(parameters_json);

        std::vector<std::shared_ptr<vci::interceptor::Payload>> payloads;
        payloads.push_back(parameters);
        auto message =
            std::make_shared<vci::interceptor::MessageOut>("GET_IMAGES", payloads);    //? TODO: How to send parameter?
        messages.push_back(message);
        promises.push_back(client->async_send(message));
    }

    float total_size = 0;
    for(auto& promise: promises)
    {
        auto response = promise->wait();
        for(auto it = response->payload().begin() + 1; it != response->payload().end(); ++it)
        {
            file_data.push_back(std::vector<uint8_t>((*it)->Data(), (*it)->Data() + (*it)->Size()));
            total_size += (float)(*it)->Size();
        }
    }

    _rgb_logger.logSample(total_size);

    return file_data;
}

void VCIRealTCPDatasetImporter::importCameras(const std::string& camera_config)
{
    auto message  = std::make_shared<vci::interceptor::MessageOut>("GET_CALIBRATION_FILE");
    auto response = _clients[0]->async_send(message)->wait();
    json data     = response->payload()[0]->ToJson();

    message = std::make_shared<vci::interceptor::MessageOut>("GET_CAMERA_INFO");
    for(auto& client: _clients)
    {
        response                             = client->async_send(message)->wait();
        json response_json                   = response->payload()[0]->ToJson();
        std::vector<std::string> current_ids = response_json["camera_ids"];
        _camera_ids.insert(_camera_ids.end(), current_ids.begin(), current_ids.end());
        for(auto& id: current_ids)
        {
            _client_lookup.insert(std::make_pair(id, client));
        }
    }

    json camera_data = data["cameras"];
    std::vector<glm::mat4> host_view_projections;
    int id = 0;
    for(int j = 0; j < _camera_ids.size(); ++j)
    {
        for(auto it = camera_data.begin(); it != camera_data.end(); ++it)
        {
            std::string name = (*it)["camera_id"];

            if(name != _camera_ids[j]) continue;
            uint32_t camera_id = id;    //(*it)["camera_id"];

            // if(name != "ximea_IMX530_RGB") continue;

            std::vector<double> extrinsics_data = (*it)["extrinsics"]["view_matrix"];
            std::vector<double> intrinsics_data = (*it)["intrinsics"]["camera_matrix"];

            std::vector<int> resolution = (*it)["intrinsics"]["resolution"];
            uint32_t width              = resolution[0] / 2;
            uint32_t height             = resolution[1] / 2;
            _width                      = width;
            _height                     = height;

            glm::mat4 extrinsic_matrix = glm::make_mat4(extrinsics_data.data());
            // extrinsic_matrix[2]        = -1.0f * extrinsic_matrix[2];
            extrinsic_matrix = glm::transpose(extrinsic_matrix);

            glm::mat4 inv_extrinsics = glm::inverse(extrinsic_matrix);
            glm::mat3 rotation       = glm::mat3(inv_extrinsics);
            glm::vec3 position       = glm::vec3(inv_extrinsics[3]);
            position.y += _header.floor_offset;

            glm::mat3 mi_to_gl(1);
            mi_to_gl[0][0] = 1.0f;
            mi_to_gl[1][1] = -1.0f;
            mi_to_gl[2][2] = -1.0f;

            extrinsic_matrix    = glm::mat4(mi_to_gl * glm::transpose(rotation) * mi_to_gl);
            extrinsic_matrix[3] = glm::vec4(-mi_to_gl * glm::transpose(rotation) * position, 1);

            extrinsic_matrix = extrinsic_matrix * _header.to_world;

            float fx = (float)intrinsics_data[0] / 2.0f;
            float fy = (float)intrinsics_data[4] / 2.0f;
            float cx = (float)intrinsics_data[2] / 2.0f;
            float cy = (float)intrinsics_data[5] / 2.0f;
            float n  = 0.01f;
            float f  = 1000.0f;

            float optical_center_x = -1.0f * ((float)width - 2 * cx) / (float)width;
            float optical_center_y = ((float)height - 2.0f * cy) / (float)height;
            float fov_x            = -2.0f * glm::atan((float)width / (2.0f * fx));
            float fov_y            = -2.0f * glm::atan((float)height / (2.0f * fy));

            glm::mat4 intrinsic_matrix(0);
            intrinsic_matrix[0][0] = 2.0f * fx / (float)_width;
            intrinsic_matrix[1][1] = 2.0f * fy / (float)_height;
            intrinsic_matrix[0][2] = ((float)_width - 2.0f * cx) / ((float)_width);
            intrinsic_matrix[1][2] = (-(float)_height + 2.0f * cy) / ((float)_height);
            intrinsic_matrix[2][2] = -(f + n) / (f - n);
            intrinsic_matrix[2][3] = -(2.0f * f * n) / (f - n);
            intrinsic_matrix[3][2] = -1.0f;
            intrinsic_matrix       = glm::transpose(intrinsic_matrix);


            float aspect_ratio = (float)width / (float)height;
            atcg::CameraExtrinsics extrinsics;
            atcg::CameraIntrinsics intrinsics;
            intrinsics.setAspectRatio(aspect_ratio);
            atcg::ref_ptr<atcg::PerspectiveCamera> cam =
                atcg::make_ref<atcg::PerspectiveCamera>(extrinsics, intrinsics);

            cam->setView(extrinsic_matrix);
            cam->setProjection(intrinsic_matrix);
            _cameras.push_back(CameraData {name + std::to_string(camera_id), width, height, camera_id, cam});

            host_view_projections.push_back(cam->getViewProjection());
            ++id;

            if(id >= _camera_ids.size()) break;
        }
    }

    _view_projection_tensor = atcg::createHostTensorFromPointer((float*)host_view_projections.data(),
                                                                {(int)host_view_projections.size(), 4, 4})
                                  .to(torch::kCUDA);

    _view_projection_tensor = _view_projection_tensor.transpose(1, 2);

    _num_cameras = host_view_projections.size();
}
#endif

PanopticDatasetImporter::PanopticDatasetImporter(const DatasetHeader& header) : DatasetImporter(header)
{
    importCameras(header.camera_path);
}

PanopticDatasetImporter::~PanopticDatasetImporter() {}

std::vector<torch::Tensor> PanopticDatasetImporter::getMasks(const uint32_t frame_idx, const torch::Tensor& valid)
{
    // TODO;
    return {};
}

std::vector<torch::Tensor> PanopticDatasetImporter::getNormals(const uint32_t frame_idx, const torch::Tensor& valid)
{
    // TODO;
    return {};
}

std::vector<std::vector<uint8_t>> PanopticDatasetImporter::getImages(const uint32_t frame_idx,
                                                                     const torch::Tensor& valid)
{
    std::vector<std::vector<uint8_t>> filenames_rgb;

    // TODO
    // for(uint32_t i = 0; i < num_cameras(); ++i)
    // {
    //     std::string name = _cameras[i].name;
    //     std::stringstream frame;
    //     frame << std::setfill('0') << std::setw(8) << frame_idx;
    //     filenames_rgb.push_back(_root_path + "/hdImgs_undistorted/" + name + "/" + name + "_" + frame.str() +
    //     ".jpg"); filenames_mask.push_back(_root_path + "/hdMasks_undistorted/" + name + "/" + name + "_" +
    //     frame.str() + ".bin");
    // }

    return filenames_rgb;
}

void PanopticDatasetImporter::importCameras(const std::string& camera_config)
{
    json data;

    try
    {
        std::fstream f(_root_path + "/" + camera_config);
        data = json::parse(f);
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Failed to load camera file '{0}'\n   {1}", (_root_path + "/" + camera_config).c_str(), e.what());
        return;
    }

    json camera_data = data["cameras"];
    std::vector<glm::mat4> host_view_projections;
    uint32_t i = 0;
    for(auto it = camera_data.begin(); it != camera_data.end(); ++it)
    {
        std::string name   = (*it)["name"];
        std::string type   = (*it)["type"];
        uint32_t camera_id = (*it)["node"];

        if(type != "hd") continue;

        std::vector<double> rotation_data;
        auto rotation_pointer = (*it)["R"];
        for(auto r_it = rotation_pointer.begin(); r_it != rotation_pointer.end(); ++r_it)
        {
            for(auto v_it = r_it->begin(); v_it != r_it->end(); ++v_it)
            {
                rotation_data.push_back(double((*v_it)));
            }
        }

        std::vector<double> translation_data;
        auto translation_pointer = (*it)["t"];
        for(auto r_it = translation_pointer.begin(); r_it != translation_pointer.end(); ++r_it)
        {
            for(auto v_it = r_it->begin(); v_it != r_it->end(); ++v_it)
            {
                translation_data.push_back(double((*v_it)));
            }
        }

        std::vector<double> intrinsics_data;
        auto intrinsics_pointer = (*it)["K"];
        for(auto r_it = intrinsics_pointer.begin(); r_it != intrinsics_pointer.end(); ++r_it)
        {
            for(auto v_it = r_it->begin(); v_it != r_it->end(); ++v_it)
            {
                intrinsics_data.push_back(double((*v_it)));
            }
        }

        std::vector<int> resolution = (*it)["resolution"];
        uint32_t width              = resolution[0];
        uint32_t height             = resolution[1];
        _width                      = width;
        _height                     = height;

        float fx = (float)intrinsics_data[0];
        float fy = (float)intrinsics_data[4];
        float cx = (float)intrinsics_data[2];
        float cy = (float)intrinsics_data[5];
        float n  = 0.01f;
        float f  = 1000.0f;

        glm::mat4 intrinsic_matrix(0);
        intrinsic_matrix[0][0] = 2.0f * fx / (float)_width;
        intrinsic_matrix[1][1] = 2.0f * fy / (float)_height;
        intrinsic_matrix[0][2] = ((float)_width - 2.0f * cx) / ((float)_width);
        intrinsic_matrix[1][2] = (-(float)_height + 2.0f * cy) / ((float)_height);
        intrinsic_matrix[2][2] = -(f + n) / (f - n);
        intrinsic_matrix[2][3] = -(2.0f * f * n) / (f - n);
        intrinsic_matrix[3][2] = -1.0f;
        intrinsic_matrix       = glm::transpose(intrinsic_matrix);


        float aspect_ratio = (float)width / (float)height;
        atcg::CameraExtrinsics extrinsics_;
        atcg::CameraIntrinsics intrinsics;
        intrinsics.setAspectRatio(aspect_ratio);
        atcg::ref_ptr<atcg::PerspectiveCamera> cam = atcg::make_ref<atcg::PerspectiveCamera>(extrinsics_, intrinsics);

        glm::mat3 R = glm::make_mat3(rotation_data.data());
        R           = glm::transpose(R);
        glm::vec3 t = glm::make_vec3(translation_data.data()) / 100.0;

        glm::mat3 rotation = glm::transpose(R);
        glm::vec3 position = -glm::transpose(R) * t;
        position.y += _header.floor_offset;
        glm::mat3 cv_to_gl(1);
        cv_to_gl[1][1] = -1.0f;
        cv_to_gl[2][2] = -1.0f;

        glm::mat4 extrinsics(cv_to_gl * rotation * cv_to_gl);
        extrinsics[3] = glm::vec4(cv_to_gl * position, 1.0f);

        extrinsics = glm::inverse(extrinsics);
        // extrinsic_matrix = cv_to_gl * extrinsic_matrix * cv_to_gl;

        cam->setView(extrinsics);
        cam->setProjection(intrinsic_matrix);
        _cameras.push_back(CameraData {name, width, height, camera_id, cam});

        host_view_projections.push_back(cam->getViewProjection());
    }

    _view_projection_tensor = atcg::createHostTensorFromPointer((float*)host_view_projections.data(),
                                                                {(int)host_view_projections.size(), 4, 4})
                                  .to(torch::kCUDA);

    _view_projection_tensor = _view_projection_tensor.transpose(1, 2);

    _num_cameras = host_view_projections.size();
}

TCPDatasetImporter::TCPDatasetImporter(const DatasetHeader& header) : DatasetImporter(header)
{
    // Connect to server
    if(_socket_mask.connect(sf::IpAddress::resolve(header.server_ip).value(), header.server_port) !=
       sf::Socket::Status::Done)
    {
        ATCG_ERROR("Could not connect to server {0}:{1}. Aborting...", header.server_ip, header.server_port);
        return;
    }

    if(_socket_rgb.connect(sf::IpAddress::resolve(header.server_ip).value(), header.server_port) !=
       sf::Socket::Status::Done)
    {
        ATCG_ERROR("Could not connect to server {0}:{1}. Aborting...", header.server_ip, header.server_port);
        return;
    }

    importCameras(header.camera_path);
}

TCPDatasetImporter::~TCPDatasetImporter()
{
    _socket_mask.disconnect();
    _socket_rgb.disconnect();
}

template<typename T>
void TCPDatasetImporter::sendRequest(sf::TcpSocket& target_socket,
                                     const RequestHeader& request,
                                     const T* data,
                                     const uint32_t size)
{
    sf::Packet packet;
    packet << uint8_t(request.request_type);
    packet << request.frame_idx;
    packet << request.dataset_name;

    if(data)
    {
        packet << size;
        for(int i = 0; i < size; ++i)
        {
            packet << data[i];
        }
    }


    if(target_socket.send(packet) != sf::Socket::Status::Done)
    {
        ATCG_ERROR("Request failed!");
    }
}

torch::Tensor TCPDatasetImporter::receiveData(sf::TcpSocket& target_socket)
{
    torch::Tensor rec_data = torch::empty({5000000}, atcg::TensorOptions::uint8HostOptions());
    std::size_t received;
    std::size_t total_received = 0;

    // First, we need to fetch data until we have received the first 4 bytes -> number of expected bytes
    do
    {
        target_socket.receive((char*)rec_data.data_ptr() + total_received, sizeof(uint32_t) - total_received, received);
        total_received += received;
    } while(total_received < sizeof(uint32_t));

    uint32_t read_offset   = 0;
    uint32_t expected_size = atcg::NetworkUtils::readInt<int32_t>(rec_data.data_ptr<uint8_t>(), read_offset);

    // Do not count header as part of the message
    total_received = 0;
    while(total_received < expected_size)
    {
        target_socket.receive((char*)((uint8_t*)rec_data.data_ptr() + total_received),
                              rec_data.numel() - total_received,
                              received);
        total_received += received;

        if(total_received >= rec_data.numel())
        {
            // If we overflow our buffer, resize
            rec_data.resize_(2 * rec_data.numel());
        }
    }

    // Zero terminate data
    rec_data.resize_(total_received + 1);
    rec_data.index_put_({-1}, '\0');
    return rec_data;
}

std::vector<torch::Tensor> TCPDatasetImporter::getMasks(const uint32_t frame_idx, const torch::Tensor& valid)
{
    RequestHeader request;
    request.dataset_name = _header.name;
    request.frame_idx    = frame_idx;
    request.request_type = RequestType::MASK;

    torch::Tensor valid_bool = valid.to(torch::kBool).cpu();
    torch::Tensor camera_indices =
        torch::arange((int)num_cameras(), atcg::TensorOptions::int32HostOptions()).index({valid_bool});

    sendRequest(_socket_mask, request, (const uint32_t*)camera_indices.data_ptr(), camera_indices.numel());

    auto rec_data   = receiveData(_socket_mask);
    uint32_t offset = 0;

    std::vector<torch::Tensor> compressed(num_cameras());

    for(int i = 0; i < camera_indices.numel(); ++i)
    {
        uint32_t image_size = atcg::NetworkUtils::readInt<uint32_t>(rec_data.data_ptr<uint8_t>(), offset);

        compressed[i] = atcg::createHostTensorFromPointer((int32_t*)(rec_data.data_ptr<uint8_t>() + offset),
                                                          {(int)(image_size / sizeof(uint32_t))})
                            .cuda();
        offset += image_size;
    }

    return compressed;
}

std::vector<torch::Tensor> TCPDatasetImporter::getNormals(const uint32_t frame_idx, const torch::Tensor& valid)
{
    // TODO;
    return {};
}

std::vector<std::vector<uint8_t>> TCPDatasetImporter::getImages(const uint32_t frame_idx, const torch::Tensor& valid)
{
    RequestHeader request;
    request.dataset_name = _header.name;
    request.frame_idx    = frame_idx;
    request.request_type = RequestType::IMAGES;

    torch::Tensor valid_bool = valid.to(torch::kBool).cpu();
    torch::Tensor camera_indices =
        torch::arange((int)num_cameras(), atcg::TensorOptions::int32HostOptions()).index({valid_bool});

    sendRequest(_socket_rgb, request, (const uint32_t*)camera_indices.data_ptr(), camera_indices.numel());

    auto rec_data   = receiveData(_socket_rgb);
    uint32_t offset = 0;

    std::vector<std::vector<uint8_t>> file_data(3);

    for(int i = 0; i < camera_indices.numel(); ++i)
    {
        uint32_t image_size = atcg::NetworkUtils::readInt<uint32_t>(rec_data.data_ptr<uint8_t>(), offset);

        file_data[i].resize(image_size);
        std::memcpy(file_data[i].data(), rec_data.data_ptr<uint8_t>() + offset, image_size);
        offset += image_size;
    }

    return file_data;
}

std::vector<torch::Tensor> VCIDatasetImporter::getNormals(const uint32_t frame_idx, const torch::Tensor& valid) 
{   
    // TODO 
    return {};
}

void TCPDatasetImporter::importCameras(const std::string& camera_config)
{
    // Ask server about camera data
    RequestHeader request;
    request.dataset_name = _header.name;
    request.frame_idx    = 0;    // Unused
    request.request_type = RequestType::CAMERA;

    sendRequest(_socket_rgb, request, (const uint32_t*)0, 0);

    auto rec_data = receiveData(_socket_rgb);

    json data;
    try
    {
        data = json::parse(rec_data.data_ptr<uint8_t>());
    }
    catch(const std::exception& e)
    {
        ATCG_ERROR("Failed to load camera file\n   {1}", e.what());
        return;
    }

    json camera_data = data["cameras"];
    std::vector<glm::mat4> host_view_projections;
    uint32_t i = 0;
    for(auto it = camera_data.begin(); it != camera_data.end(); ++it)
    {
        uint32_t camera_id = (*it)["camera_id"];
        std::string name   = (*it)["camera_model_name"];

        if(name != "ximea_IMX530_RGB") continue;

        std::vector<double> extrinsics_data = (*it)["extrinsics"]["view_matrix"];
        std::vector<double> intrinsics_data = (*it)["intrinsics"]["camera_matrix"];

        std::vector<int> resolution = (*it)["intrinsics"]["resolution"];
        uint32_t width              = resolution[0] / 2;
        uint32_t height             = resolution[1] / 2;
        _width                      = width;
        _height                     = height;

        glm::mat4 extrinsic_matrix = glm::make_mat4(extrinsics_data.data());
        // extrinsic_matrix[2]        = -1.0f * extrinsic_matrix[2];
        extrinsic_matrix = glm::transpose(extrinsic_matrix);

        glm::mat4 inv_extrinsics = glm::inverse(extrinsic_matrix);
        glm::mat3 rotation       = glm::mat3(inv_extrinsics);
        glm::vec3 position       = glm::vec3(inv_extrinsics[3]);
        position.y += _header.floor_offset;

        glm::mat3 mi_to_gl(1);
        mi_to_gl[0][0] = -1.0f;

        extrinsic_matrix    = glm::mat4(mi_to_gl * glm::transpose(rotation) * mi_to_gl);
        extrinsic_matrix[3] = glm::vec4(-mi_to_gl * glm::transpose(rotation) * position, 1);

        float fx = (float)intrinsics_data[0] / 2.0f;
        float fy = (float)intrinsics_data[4] / 2.0f;
        float cx = (float)intrinsics_data[2] / 2.0f;
        float cy = (float)intrinsics_data[5] / 2.0f;
        float n  = 0.01f;
        float f  = 1000.0f;

        float optical_center_x = -1.0f * ((float)width - 2 * cx) / (float)width;
        float optical_center_y = ((float)height - 2.0f * cy) / (float)height;
        float fov_x            = -2.0f * glm::atan((float)width / (2.0f * fx));
        float fov_y            = -2.0f * glm::atan((float)height / (2.0f * fy));

        glm::mat4 intrinsic_matrix(0);
        intrinsic_matrix[0][0] = 2.0f * fx / (float)_width;
        intrinsic_matrix[1][1] = 2.0f * fy / (float)_height;
        intrinsic_matrix[0][2] = ((float)_width - 2.0f * cx) / ((float)_width);
        intrinsic_matrix[1][2] = (-(float)_height + 2.0f * cy) / ((float)_height);
        intrinsic_matrix[2][2] = -(f + n) / (f - n);
        intrinsic_matrix[2][3] = -(2.0f * f * n) / (f - n);
        intrinsic_matrix[3][2] = -1.0f;
        intrinsic_matrix       = glm::transpose(intrinsic_matrix);


        float aspect_ratio = (float)width / (float)height;
        atcg::CameraExtrinsics extrinsics;
        atcg::CameraIntrinsics intrinsics;
        intrinsics.setAspectRatio(aspect_ratio);
        atcg::ref_ptr<atcg::PerspectiveCamera> cam = atcg::make_ref<atcg::PerspectiveCamera>(extrinsics, intrinsics);

        cam->setView(extrinsic_matrix);
        cam->setProjection(intrinsic_matrix);
        _cameras.push_back(CameraData {name + std::to_string(camera_id), width, height, camera_id, cam});

        host_view_projections.push_back(cam->getViewProjection());
    }

    _view_projection_tensor = atcg::createHostTensorFromPointer((float*)host_view_projections.data(),
                                                                {(int)host_view_projections.size(), 4, 4})
                                  .to(torch::kCUDA);

    _view_projection_tensor = _view_projection_tensor.transpose(1, 2);

    _num_cameras = host_view_projections.size();
}

atcg::ref_ptr<DatasetImporter> createDatasetImporter(const DatasetHeader& header)
{
    switch(header.type)
    {
        case DatasetHeader::DatasetType::ATCG:
        {
            return atcg::make_ref<ATCGDatasetImporter>(header);
        }
        break;
        case DatasetHeader::DatasetType::VCI:
        {
            return atcg::make_ref<VCIDatasetImporter>(header);
        }
        break;
        case DatasetHeader::DatasetType::VCI_REAL:
        {
            return atcg::make_ref<VCIRealDatasetImporter>(header);
        }
        break;
#ifndef _WIN32
        case DatasetHeader::DatasetType::VCI_REAL_TCP:
        {
            return atcg::make_ref<VCIRealTCPDatasetImporter>(header);
        }
        break;
#endif
        case DatasetHeader::DatasetType::PANOPTIC:
        {
            return atcg::make_ref<PanopticDatasetImporter>(header);
        }
        break;
        case DatasetHeader::DatasetType::TCP:
        {
            return atcg::make_ref<TCPDatasetImporter>(header);
        }
        break;
    }

    return nullptr;
}

}    // namespace rift
#include <interceptor/payload.h>

#include <iostream>

#include <interceptor/pybind11_json.hpp>

namespace vci {
namespace interceptor {

Payload::Payload(const unsigned char* data, size_t size, PayloadType type)
  : data_(data)
  , size_(size)
  , type_(type) {
}

const unsigned char* Payload::Data() const {
  if (data_ != nullptr) {
    return data_;
  } else {
    return buffer_.data();
  }
}

size_t Payload::Size() const {
  if (data_ != nullptr) {
    return size_;
  } else {
    return buffer_.size();
  }
  return size_;
}

PayloadType Payload::Type() const {
  return type_;
}

std::shared_ptr<Payload> Payload::WrapRawPtr(const unsigned char* data, size_t size) {
  return std::make_shared<Payload>(data, size, PayloadType::RawPtrPayload);
}

std::shared_ptr<Payload> Payload::WrapPyBytes(const pybind11::bytes& data) {
  return std::make_shared<PyBytesPayload>(data);
}

std::shared_ptr<Payload> Payload::FromJson(const nlohmann::json& json_obj) {
  std::vector<uint8_t> bson_buffer = nlohmann::json::to_bson(json_obj);
  auto payload = std::make_shared<Payload>();
  payload->buffer_.assign(
    std::make_move_iterator(bson_buffer.begin()),
    std::make_move_iterator(bson_buffer.end()));
  payload->type_ = PayloadType::BsonPayload;
  return payload;
}

std::shared_ptr<Payload> Payload::FromPyObject(const pybind11::object& py_obj) {
  return FromJson(py_obj);
}

pybind11::memoryview Payload::PyMemoryView() {
  // std::cout << "Payload::PyMemoryView" << std::endl;
  return pybind11::memoryview::from_memory(Data(), Size());
  // std::cout << "Payload::ViewPyBytes Got memoryview" << std::endl;
  // auto bytes = pybind11::bytes(Data(), Size());
  // std::cout << "Payload::ViewPyBytes Got bytes" << std::endl;
  // return bytes;
}

nlohmann::json Payload::ToJson() {
  return nlohmann::json::from_bson(
    Data(),
    Data() + Size());
}

pybind11::object Payload::ToPyObject() {
  return ToJson();
}

PyBytesPayload::PyBytesPayload(const pybind11::bytes& data)
  : Payload(
    reinterpret_cast<const unsigned char*>(PyBytes_AsString(data.ptr())),
    PyBytes_Size(data.ptr()),
    PayloadType::RawPtrPayload
    )
  , data_(data) {
}

} // namespace interceptor
} // namespace vci

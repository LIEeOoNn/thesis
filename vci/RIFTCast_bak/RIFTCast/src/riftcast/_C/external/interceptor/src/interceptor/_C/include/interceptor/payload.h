#ifndef VCI_INTERCEPTOR_PAYLOAD_H
#define VCI_INTERCEPTOR_PAYLOAD_H

#include <memory.h>

#include <pybind11/pybind11.h>
#include "nlohmann/json.hpp"

namespace vci {
namespace interceptor {

enum PayloadType {
  RawPtrPayload = 0, // Raw buffer
  StringPayload = 1, // String
  BsonPayload = 2, // bson
};


/**
  * @brief Payload of a message
  */
class Payload {
// Need convenience functions to convert strings and stuff
public: 
  Payload() = default;
  Payload(const unsigned char* data, size_t size, PayloadType type_ = PayloadType::RawPtrPayload);
  virtual ~Payload() = default;

  const unsigned char* Data() const;
  size_t Size() const;
  PayloadType Type() const;
  
  // "Wrap" methods reference the data without any copy
  // (fast, but make sure to not change before send is finished)
  static std::shared_ptr<Payload> WrapRawPtr(const unsigned char* data, size_t size);
  static std::shared_ptr<Payload> WrapPyBytes(const pybind11::bytes& data);

  // "From" methods make a copy whenn called
  // (slower than wrap, but safer)
  static std::shared_ptr<Payload> FromJson(const nlohmann::json& json_obj);
  static std::shared_ptr<Payload> FromPyObject(const pybind11::object& py_obj);

  pybind11::memoryview PyMemoryView();
  nlohmann::json ToJson();
  pybind11::object ToPyObject();
  
private:
  const unsigned char* data_ = nullptr;
  size_t size_ = 0;
  PayloadType type_;
  nlohmann::json meta_; // For internal use
  std::vector<unsigned char> buffer_; // For converted data
};

/**
 * @brief Extension that stores the underlying bytes object to avoid destruction
 * 
 */
class PyBytesPayload : public Payload {
public:
  PyBytesPayload(const pybind11::bytes& data);

private:
  const pybind11::bytes data_;
};

} // namespace interceptor
} // namespace vci

#endif // VCI_INTERCEPTOR_PAYLOAD_H

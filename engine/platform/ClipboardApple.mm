// macOS clipboard attachments (Platform::clipboard_attachment): NSPasteboard knows copied
// files (Finder) and converts images that only come as TIFF (Preview, some browsers) to PNG,
// which SDL's MIME-type clipboard does not.

#import <AppKit/AppKit.h>

#include "platform/Platform.h"

namespace engine {

bool apple_clipboard_attachment(Platform::ClipboardAttachment& out) {
    @autoreleasepool {
        NSPasteboard* pb = [NSPasteboard generalPasteboard];
        if (pb == nil) return false;

        // Files copied in Finder (they also come with their names as text and their icons as images).
        NSArray* urls = [pb readObjectsForClasses:@[ [NSURL class] ]
                                          options:@{NSPasteboardURLReadingFileURLsOnlyKey : @YES}];
        for (NSURL* url in urls) {
            if ([url isFileURL] && [url path] != nil) out.files.emplace_back([[url path] UTF8String]);
        }
        if (!out.files.empty()) return true;

        NSString* image_type = [pb availableTypeFromArray:@[ NSPasteboardTypePNG, NSPasteboardTypeTIFF ]];
        if (image_type == nil) return true;  // no image: text or nothing
        // Text with a picture of itself (a word processor, a spreadsheet) is pasted as text; a
        // copied image may come with its address, which is not what the user meant to paste.
        if (NSString* text = [pb stringForType:NSPasteboardTypeString]) {
            NSString* t = [text stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
            const bool address = ([t hasPrefix:@"http://"] || [t hasPrefix:@"https://"]) &&
                                 [t rangeOfCharacterFromSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]].location == NSNotFound;
            if (t.length > 0 && !address) return true;
        }

        NSData* png = nil;
        if ([image_type isEqualToString:NSPasteboardTypePNG]) {
            png = [pb dataForType:NSPasteboardTypePNG];
        } else if (NSData* tiff = [pb dataForType:NSPasteboardTypeTIFF]) {
            if (NSBitmapImageRep* rep = [NSBitmapImageRep imageRepWithData:tiff]) {
                png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
            }
        }
        if (png != nil && png.length > 0) {
            const auto* bytes = static_cast<const std::uint8_t*>(png.bytes);
            out.image.assign(bytes, bytes + png.length);
        }
        return true;
    }
}

}  // namespace engine
